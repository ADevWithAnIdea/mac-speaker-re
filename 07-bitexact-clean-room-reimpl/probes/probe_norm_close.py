#!/usr/bin/env python3
"""Clean-room black-box verification of Stage 01 (AULoudnessNormalizer / ldnm) closure.

Reproduces every root cause discovered via 100% black-box probing of macOS CoreAudio
(oracle.run_box / universal_host) and verifies Stage01Norm across all 8 capture tracks
at both bs=512 and bs=256:

  1. Static B-spline curve (left-to-right FMA on L_k = -100 + 5.5*k) + runtime vvexpf vs reset expf.
  2. Branch 2 exact float32 release pole a_b2 = 0.9954049587249756f (0x3f7ed2dc).
  3. Branch 1 dimensionless adaptive release multiplier u (1000.0f -> 1.0f via FMA,
     tau = 0.064f * u) across bs = 64, 128, 256, 512.
  4. Branch 3 pf64_ring = 1.0e-7f startup initialization (-58/-59/-60 dB onset).
  5. Branch 3 1001-bin float32 histogram [-100, 0] LKFS:
       - bin_p[1001] built via 16-byte-aligned vDSP_vramp(-100.0f, 0.1f, 1001) + vvexpf
         (single-bin 10%-duty 7680-period interferometer, zero Branch 1/2 interference).
       - float32 hist_w[1001] summed with vDSP_sve / vDSP_dotpr, non-FMA
         L_I = 10.0f * log10f(pg / wg) - 0.691f, decayed with expf(-dt4k / tau) via vDSP_vsmul.
       - adaptive forgetting tau(R) = 5.0 - 12.0 * (log(R) / 2.30259)^2 for R in (1, sqrt(10)).
  6. Full 8-track verification at bs=512 (vs captured 01_Norm.f32) and bs=256 (vs live oracle).
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

ALL_8_TRACKS = [
    "system_sounds_v075_Poff",
    "system_sounds_v100_Poff",
    "system_sounds_v100_Pdef",
    "speech_v100_Poff",
    "speech_v100_Pdef",
    "music_synth_v100_Poff",
    "step_transients_v100_Poff",
    "stepped_pink_v100_Pdef",
]


def make_sine_stereo(n_frames: int, db: float, freq: float = 1000.0, start: int = 0) -> array.array:
    amp = 10.0 ** (db / 20.0)
    buf = array.array("f", [0.0] * (2 * n_frames))
    w = 2.0 * math.pi * freq / SR
    for i in range(start, n_frames):
        v = amp * math.sin(w * i)
        buf[2 * i] = v
        buf[2 * i + 1] = v
    return buf


def probe_static_curve() -> None:
    print("=== [1] Static B-spline + runtime vvexpf vs reset expf ===")
    x = array.array("f", [0.0] * (2 * 2048))
    for i in range(1024, 2048):
        x[2 * i] = 1e-6
        x[2 * i + 1] = 1e-6
    pts = [-35.0, -29.0, -23.0, -21.272129, -20.823048, -18.0, -17.5, -14.5, -12.0, -9.0, -6.5, -3.0]
    exact = 0
    max_ulp = 0
    for L in pts:
        ym = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, L)])
        st = Stage01Norm.from_introspect(exp_reset_lkfs=L)
        yo = st.process_interleaved(x, block_size=512)
        s = oracle.compare_f32(yo, ym)
        if s["diffs"] == 0:
            exact += 1
        max_ulp = max(max_ulp, s["max_ulp"])
    print(f"  Static curve exact 0-ULP points: {exact}/{len(pts)}, max_ulp={max_ulp}")


def probe_branch2_release() -> None:
    print("\n=== [2] Branch 2 exact float32 pole a_b2 = 0x3f7ed2dc ===")
    # Loud 2 s burst to prime B2 above B1/B3, then quiet -45 dB tail where B2 releases cleanly
    n1 = 96000
    n2 = 48000
    buf = array.array("f", [0.0] * (2 * (n1 + n2)))
    a1 = 10.0 ** (-10.0 / 20.0)
    a2 = 10.0 ** (-45.0 / 20.0)
    w = 2.0 * math.pi * 1000.0 / SR
    for i in range(n1):
        v = a1 * math.sin(w * i)
        buf[2 * i] = v
        buf[2 * i + 1] = v
    for i in range(n1, n1 + n2):
        v = a2 * math.sin(w * i)
        buf[2 * i] = v
        buf[2 * i + 1] = v
    ym = oracle.run_box("Norm", buf, block_size=512)
    st = Stage01Norm.from_introspect()
    yo = st.process_interleaved(buf, block_size=512)
    # Inspect the quiet release tail (frames n1+24576 .. n1+n2)
    s_all = oracle.compare_f32(yo, ym)
    s_rel = oracle.compare_f32(yo[2 * (n1 + 24576):], ym[2 * (n1 + 24576):])
    print(
        f"  Full burst+release: SNR={s_all['snr_db']:.2f} dB diffs={s_all['diffs']}/{s_all['n']} max_ulp={s_all['max_ulp']}"
    )
    print(
        f"  Release tail:       SNR={s_rel['snr_db']:.2f} dB diffs={s_rel['diffs']}/{s_rel['n']} max_ulp={s_rel['max_ulp']}"
    )


def probe_branch1_mult() -> None:
    print("\n=== [3] Branch 1 dimensionless multiplier u (1000->1 via FMA, tau=0.064*u) ===")
    buf = make_sine_stereo(76800, -55.0, 1000.0)
    for bs in (64, 128, 256, 512):
        ym = oracle.run_box("Norm", buf, block_size=bs, overrides=[("Norm", 28, -18.0)])
        st = Stage01Norm.from_introspect(exp_reset_lkfs=-18.0)
        yo = st.process_interleaved(buf, block_size=bs)
        # Steady adapting release region (frames 20000..76800)
        s = oracle.compare_f32(yo[40000:], ym[40000:])
        print(
            f"  bs={bs:3d}: SNR={s['snr_db']:7.2f} dB  diffs={s['diffs']:5d}/{s['n']}  max_ulp={s['max_ulp']}"
        )


def probe_branch3_pf64_init() -> None:
    print("\n=== [4] Branch 3 pf64_ring = 1.0e-7f startup initialization ===")
    for db in (-58.0, -59.0, -60.0):
        buf = make_sine_stereo(48000, db, 1000.0)
        ym = oracle.run_box("Norm", buf, block_size=512)
        st = Stage01Norm.from_introspect()
        yo = st.process_interleaved(buf, block_size=512)
        s = oracle.compare_f32(yo, ym)
        print(
            f"  startup {db:5.1f} dB: SNR={s['snr_db']:7.2f} dB  diffs={s['diffs']:5d}/{s['n']}  max_ulp={s['max_ulp']}"
        )


def probe_branch3_bin_p() -> None:
    print("\n=== [5] Branch 3 single-bin vDSP_vramp(-100, 0.1, 1001) + vvexpf interferometer ===")
    # 10%-duty 7680-sample-period pulse train (exact divisor of 38400-sample 0.8 s boxcar)
    # drives Branch 3 cleanly into a single bin while Branch 1/2 stay below Branch 3.
    n_frames = 48000 * 6
    period = 7680
    duty_on = 768
    w = 2.0 * math.pi * 1000.0 / SR
    for target_db in (-25.0, -20.0, -15.0):
        # 10% duty -> peak is +10 dB above mean boxcar level
        amp = 10.0 ** ((target_db + 10.0) / 20.0)
        buf = array.array("f", [0.0] * (2 * n_frames))
        for i in range(n_frames):
            if (i % period) < duty_on:
                v = amp * math.sin(w * i)
                buf[2 * i] = v
                buf[2 * i + 1] = v
        ym = oracle.run_box("Norm", buf, block_size=512, overrides=[("Norm", 28, target_db)])
        st = Stage01Norm.from_introspect(exp_reset_lkfs=target_db)
        yo = st.process_interleaved(buf, block_size=512)
        # Steady tail (last 2 s)
        s = oracle.compare_f32(yo[2 * 48000 * 4:], ym[2 * 48000 * 4:])
        print(
            f"  10%-duty single-bin ~{target_db:5.1f} dB: SNR={s['snr_db']:7.2f} dB  diffs={s['diffs']:6d}/{s['n']}  max_ulp={s['max_ulp']}"
        )


def verify_all_8_tracks() -> None:
    for bs in (512, 256):
        print(f"\n=== [6] Full 8-track verification @ bs={bs} ===")
        tot_diffs = 0
        tot_n = 0
        n_zero = 0
        for track in ALL_8_TRACKS:
            x = oracle.read_f32(oracle.CAPTURES_DIR / track / "00_in.f32")
            ref = (
                oracle.read_f32(oracle.CAPTURES_DIR / track / "01_Norm.f32")
                if bs == 512
                else oracle.run_box("Norm", x, block_size=256)
            )
            st = Stage01Norm.from_introspect()
            y = st.process_interleaved(x, block_size=bs)
            s = oracle.compare_f32(y, ref)
            tot_diffs += s["diffs"]
            tot_n += s["n"]
            if s["diffs"] == 0:
                n_zero += 1
            snr_str = "   INF" if math.isinf(s["snr_db"]) else f"{s['snr_db']:6.2f}"
            pct = 100.0 * s["diffs"] / s["n"]
            print(
                f"  {track:27s}: SNR={snr_str} dB  diffs={s['diffs']:6d}/{s['n']:7d} "
                f"({pct:5.3f}%)  max_abs={s['max_abs']:.3e}  max_ulp={s['max_ulp']}"
            )
        exact_pct = 100.0 * (1.0 - tot_diffs / tot_n)
        print(
            f"  TOTAL (bs={bs}): {n_zero}/8 tracks literal 0-ULP | "
            f"{tot_diffs}/{tot_n} diffs ({exact_pct:.3f}% exact samples)"
        )


if __name__ == "__main__":
    probe_static_curve()
    probe_branch2_release()
    probe_branch1_mult()
    probe_branch3_pf64_init()
    probe_branch3_bin_p()
    verify_all_8_tracks()
