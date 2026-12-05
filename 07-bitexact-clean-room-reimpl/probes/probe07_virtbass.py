"""Probe 07: Black-box characterization & verification of 02_VirtBass ('vben').

Clean-room probing via `oracle.run_box("VirtBass", ...)` and captured stage pairs
(`01_Norm.f32 -> 02_VirtBass.f32`):
  1) Exact 0-ULP verification of Bypass (p15=1), Monitor=0, and the Stereo Dry
     High-Pass + Phase-Matching Allpass path (`vDSP_biquadm`: LR8 HP(fc) -> AP3(fc)
     -> AP3(f_hi) @ 48 kHz) via anti-phase stereo stimulus (`L = +x, R = -x`,
     canceling mono low-end identically) across block sizes bs = 1..512.
  2) Volume (`mvsc = 0.25, 0.5, 0.75, 1.0`) independence verification (0 ULP).
  3) Isolated sub-block verification on `system_sounds`:
       - Monitor=2 (Mono LR8 LP @ 48k -> decim6 -> interp6*6 -> 7th-order Elliptic AI)
       - Dry Full (Stereo Dry HP+AP + Mono Dry Low-End AP3@fc->AP3@f_hi @ 8k)
       - Monitor=3 Wet Harmonics (ALC=0 and ALC=1, NLD=3: 3.8*tanh(0.8*u))
       - Monitor=1 Stock Full
  4) Multi-block-size verification (bs = 1, 2, 3, 4, 8, 16, 48, 256, 512) on
     non-multiple-of-24 length audio (`1031` frames) and `16384` frames.
  5) Nonlinear harmonic & ALC amplitude sweep (60 Hz & 100 Hz @ amp = 0.004..1.0).
  6) Full-length verification on all captured tracks (`system_sounds`, `speech`,
     `music_synth`, `bass_sines`, `step_transients`, `stepped_pink`, `dynamic_probe`).
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle
from stages.stage02_virtbass import Stage02VirtBass


def main() -> None:
    params = oracle.get_box_params("AID37_general", "VirtBass")
    print("=== 0. AID37_general VirtBass Stock Parameters ===")
    for pid in sorted(params):
        p = params[pid]
        val = p.get("val", p.get("cur"))
        print(f"  p{pid:2d} {p['name']:38s}: {val}")

    x_sys_full = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")
    x_sys_2s = x_sys_full[: 96000 * 2]

    # 1) Exact 0-ULP checks: Bypass, Monitor=0, and Stereo Dry HP + AP across bs = 1..512
    print("\n=== 1. Exact 0-ULP Sub-blocks (Bypass, Monitor=0, Stereo Dry HP+AP) ===")
    for label, ov in [("Bypass=1 (p15=1)", {15: 1.0}), ("Monitor=0 (Input)", {1: 0.0})]:
        ov_l = [("VirtBass", k, v) for k, v in ov.items()]
        ref = oracle.run_box("VirtBass", x_sys_2s, block_size=512, overrides=ov_l)
        st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        pred = st.process_interleaved(x_sys_2s, block_size=512)
        print(" ", oracle.fmt_cmp(label, oracle.compare_f32(ref, pred)))

    # Anti-phase stereo stimulus: L = +x, R = -x => mono = 0.5*(L+R) = 0.0 identically!
    n_anti = 4096
    x_anti = array.array("f", [0.0] * (n_anti * 2))
    for i in range(n_anti):
        v = x_sys_2s[2 * i]
        x_anti[2 * i] = v
        x_anti[2 * i + 1] = -v
    for bs in (1, 2, 3, 4, 7, 8, 16, 48, 256, 512):
        ref = oracle.run_box("VirtBass", x_anti, block_size=bs)
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x_anti, block_size=bs)
        print(" ", oracle.fmt_cmp(f"Dry HP+AP (anti-phase) bs={bs:3d}", oracle.compare_f32(ref, pred)))

    # 2) Volume (mvsc) independence check
    print("\n=== 2. Volume (mvsc) Independence Check (48000 fr system_sounds) ===")
    x_1s = x_sys_2s[: 48000 * 2]
    ref_v1 = oracle.run_box("VirtBass", x_1s, mvsc=1.0, block_size=512)
    st_stock = Stage02VirtBass.from_virtbass_params(params)
    pred_1s = st_stock.process_interleaved(x_1s, block_size=512)
    for mv in (0.25, 0.50, 0.75, 1.00):
        ref_m = oracle.run_box("VirtBass", x_1s, mvsc=mv, block_size=512)
        c_inv = oracle.compare_f32(ref_v1, ref_m)
        c_mod = oracle.compare_f32(ref_m, pred_1s)
        print(
            f"  mvsc={mv:.2f}: vs mvsc=1.0 exact={str(c_inv['exact']):5s} (ulp={c_inv['max_ulp']}) | "
            + oracle.fmt_cmp("vs Stage02", c_mod)
        )

    # 3) Isolated sub-blocks on system_sounds (2.0s)
    print("\n=== 3. Isolated Sub-Blocks on system_sounds (96000 fr = 2.0s, bs=512) ===")
    sub_cases = [
        ("Monitor=2 (Dry LP + Ell7 AI)", {1: 2.0}),
        ("Dry Full (p7=-100dB, ALC=0)", {1: 1.0, 7: -100.0, 8: 0.0, 0: 0.0}),
        ("Monitor=3 Wet (ALC=0, NLD=3)", {1: 3.0, 0: 0.0}),
        ("Monitor=3 Wet (ALC=1, NLD=3)", {1: 3.0, 0: 1.0}),
        ("Monitor=1 Stock Full", {}),
    ]
    for label, ov in sub_cases:
        ov_l = [("VirtBass", k, v) for k, v in ov.items()] if ov else None
        ref = oracle.run_box("VirtBass", x_sys_2s, block_size=512, overrides=ov_l)
        st = Stage02VirtBass.from_virtbass_params(params, overrides=ov if ov else None)
        pred = st.process_interleaved(x_sys_2s, block_size=512)
        print(" ", oracle.fmt_cmp(label, oracle.compare_f32(ref, pred)))

    # 4) Multi-block-size check on non-multiple-of-24 length (1031 fr) & 16384 fr
    print("\n=== 4. Multi-Block-Size Sweep on system_sounds (bs = 1..512) ===")
    x_bs = x_sys_2s[: 16384 * 2]
    for bs in (1, 2, 3, 4, 8, 16, 48, 256, 512):
        ref = oracle.run_box("VirtBass", x_bs, block_size=bs)
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x_bs, block_size=bs)
        print(" ", oracle.fmt_cmp(f"sys16384 bs={bs:3d}", oracle.compare_f32(ref, pred)))
    x_odd = x_sys_2s[: 1031 * 2]
    for bs in (1, 7, 48, 512):
        ref = oracle.run_box("VirtBass", x_odd, block_size=bs)
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x_odd, block_size=bs)
        print(" ", oracle.fmt_cmp(f"sys1031  bs={bs:3d}", oracle.compare_f32(ref, pred)))

    # 5) Pure bass sine sweeps (60 Hz & 100 Hz across amplitudes 0.004..1.0)
    print("\n=== 5. Bass Sine Amplitude Sweep (N=24000 = 0.5s, stock Monitor=1 & Monitor=3) ===")
    n_sin = 24000
    for freq in (60.0, 100.0):
        for amp in (0.004, 0.05, 0.2, 0.5, 1.0):
            s = array.array("f", [0.0] * (n_sin * 2))
            for i in range(n_sin):
                v = amp * math.sin(2.0 * math.pi * freq * i / 48000.0)
                s[2 * i] = v
                s[2 * i + 1] = v
            ref1 = oracle.run_box("VirtBass", s, block_size=512)
            pred1 = Stage02VirtBass.from_virtbass_params(params).process_interleaved(s, block_size=512)
            c1 = oracle.compare_f32(ref1, pred1)

            ref3 = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 3.0)])
            pred3 = Stage02VirtBass.from_virtbass_params(params, overrides={1: 3.0}).process_interleaved(s, block_size=512)
            c3 = oracle.compare_f32(ref3, pred3)
            print(
                f"  f={freq:5.1f} Hz amp={amp:5.3f}: "
                f"Mon=1 SNR={c1['snr_db']:6.2f} dB (max={c1['max_abs']:.2e}) | "
                f"Mon=3 SNR={c3['snr_db']:6.2f} dB (max={c3['max_abs']:.2e})"
            )

    # 6) Full-length real captures (01_Norm.f32 -> 02_VirtBass.f32)
    print("\n=== 6. Full-Length Captured Tracks (01_Norm -> 02_VirtBass, bs=512) ===")
    for cap in (
        "system_sounds_v100_Poff",
        "speech_v100_Poff",
        "music_synth_v100_Poff",
        "bass_sines_v100_Poff",
        "step_transients_v100_Poff",
        "stepped_pink_v100_Poff",
        "dynamic_probe_v100_Poff",
    ):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")
        y_ref = oracle.read_f32(d / "02_VirtBass.f32")
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x, block_size=512)
        c = oracle.compare_f32(y_ref, pred)
        print(" ", oracle.fmt_cmp(f"{cap:26s} ({len(x)//2:7d} fr)", c))


if __name__ == "__main__":
    main()
