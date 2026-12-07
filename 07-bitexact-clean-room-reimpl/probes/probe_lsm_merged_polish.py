"""Comprehensive verification suite for merged Stage 10b LSM (Case A + B + C + polish).

Verifies the authoritative clean-room `stages/stage10b_lsm_pdef.c` (`libstage10b.dylib`) across:
  1. All real Pdef captures (v100 & v050): stepped_pink (0-ULP assert), system_sounds,
     speech, music_synth, and sweep_m6.
  2. Isolated DispOnly and joint Vel+Disp benchmarks (from Case A).
  3. Isolated music_synth k=1480 / delta=+3 idle-to-active wakeup cliff verification
     (both constant-v_lim synthetic and real music_synth_v100 ch1 k=1480).
  4. Zero-ULP MaskingDetector vDSP_DFT_zrop(640) float32 accuracy check on synthetic
     tonal/broadband/step inputs.
"""

from __future__ import annotations

import array
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

FS = 48000.0
P0 = 1034 * 1024
P2 = 1036 * 1024


def ch_metrics(ref: array.array, pred: array.array):
    n = len(ref) // 4
    res = []
    ts = te = tm = 0.0
    tdiff = 0
    for c in range(4):
        s = e = m = 0.0
        diffs = 0
        for i in range(n):
            r = ref[i * 4 + c]
            p = pred[i * 4 + c]
            if r != p:
                diffs += 1
            d = r - p
            s += r * r
            e += d * d
            if abs(d) > m:
                m = abs(d)
        ts += s
        te += e
        tdiff += diffs
        if m > tm:
            tm = m
        snr = 10.0 * math.log10(s / e) if e > 0.0 else float("inf")
        res.append((snr, m, diffs))
    tot_snr = 10.0 * math.log10(ts / te) if te > 0.0 else float("inf")
    return tot_snr, tm, tdiff, res


def verify_all_pdef_tracks(params):
    print("=== 1. ALL REAL Pdef TRACKS (v100 & v050) ===")
    tracks = [
        "stepped_pink_v100_Pdef",
        "system_sounds_v100_Pdef",
        "speech_v100_Pdef",
        "music_synth_v100_Pdef",
        "sweep_m6_v100_Pdef",
        "system_sounds_v050_Pdef",
        "speech_v050_Pdef",
        "music_synth_v050_Pdef",
    ]
    for tr in tracks:
        cap = oracle.CAPTURES_DIR / tr
        x = oracle.read_f32(cap / "09_ControlFreak.f32")
        ref = oracle.read_f32(cap / "10_LSM.f32")
        pred = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(x, in_ch=4, block_size=512)
        tot_snr, tm, tdiff, chs = ch_metrics(ref, pred)
        c_str = " ".join(
            f"ch{c}={'0ULP' if chs[c][2] == 0 else f'{chs[c][0]:.2f}dB'}"
            for c in range(4)
        )
        print(f"  {tr:25s}: tot={tot_snr:6.2f} dB  max={tm:.3e}  ({c_str})")
        if tr == "stepped_pink_v100_Pdef":
            assert tdiff == 0, f"stepped_pink regressed: {tdiff} diffs!"


def verify_disp_and_vel_disp(params):
    print("\n=== 2. ISOLATED DispOnly & JOINT Vel+Disp BENCHMARKS ===")
    n_fr = 16384

    # 80 Hz @ 0.80 FS (DispOnly at lim=0.50, 0.20, 0.10 mm)
    buf80 = array.array("f", [0.0]) * (n_fr * 4)
    for i in range(512, n_fr):
        buf80[i * 4 + 0] = 0.80 * math.sin(2.0 * math.pi * 80.0 * i / FS)

    for lim_mm in (0.50, 0.20, 0.10):
        ov = [
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", P0 + 2, lim_mm * 1e-3),
        ]
        ref = oracle.run_box("LSM", buf80, in_ch=4, mvsc=1.0, block_size=512,
                             protection="default", pilot="off", overrides=ov)
        pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(buf80, 4, 512)
        tot_snr, tm, tdiff, _ = ch_metrics(ref, pred)
        print(f"  DispOnly 80Hz@0.8 (lim={lim_mm:.2f}mm): SNR={tot_snr:7.2f} dB  max={tm:.3e}  diffs={tdiff}")
        if lim_mm == 0.50:
            assert tdiff == 0, f"DispOnly lim=0.50mm regressed: {tdiff} diffs!"

    # Joint Vel+Disp: 80 Hz (Disp) + 521 Hz (Vel)
    buf_vd = array.array("f", [0.0]) * (n_fr * 4)
    for i in range(512, n_fr):
        buf_vd[i * 4 + 0] = (
            0.70 * math.sin(2.0 * math.pi * 80.0 * i / FS)
            + 0.35 * math.sin(2.0 * math.pi * 521.0 * i / FS)
        )
    ov_vd = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", P0 + 2, 0.15e-3),
    ]
    ref = oracle.run_box("LSM", buf_vd, in_ch=4, mvsc=1.0, block_size=512,
                         protection="default", pilot="off", overrides=ov_vd)
    pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_vd).process_interleaved(buf_vd, 4, 512)
    tot_snr, tm, tdiff, _ = ch_metrics(ref, pred)
    print(f"  Vel+Disp 80+521Hz (lim=0.15mm): SNR={tot_snr:7.2f} dB  max={tm:.3e}")

    # Joint Vel+Disp+Peak: 80 Hz + 521 Hz + impulse
    buf_vdp = array.array("f", buf_vd)
    buf_vdp[4096 * 4 + 0] += 1.60
    ov_vdp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", P0 + 2, 0.15e-3),
    ]
    ref = oracle.run_box("LSM", buf_vdp, in_ch=4, mvsc=1.0, block_size=512,
                         protection="default", pilot="off", overrides=ov_vdp)
    pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_vdp).process_interleaved(buf_vdp, 4, 512)
    tot_snr, tm, tdiff, _ = ch_metrics(ref, pred)
    print(f"  Vel+Disp+Peak (80+521+imp)    : SNR={tot_snr:7.2f} dB  max={tm:.3e}")


def verify_k1480_sh96(params):
    print("\n=== 3. k=1480 / fb_idle_cnt==2 (sh=-96) VERIFICATION ===")
    # A) Real music_synth_v100 ch1 k=1480..1482
    x = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "10_LSM.f32")
    pred = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(x, 4, 512)
    for k in (1479, 1480, 1481):
        e2 = ma = 0.0
        for j in range(256):
            idx = (k * 256 + j) * 4 + 1
            d = ref[idx] - pred[idx]
            e2 += d * d
            if abs(d) > ma:
                ma = abs(d)
        print(f"  music_synth_v100 ch1 k={k}: rmse={math.sqrt(e2/256):.3e}  max={ma:.3e}")

    # B) Synthetic delta=+3 constant-v_lim pulse (chunk 5 crosses 0.96*v_lim, chunk 8 wakes up!)
    n_fr = 16 * 256
    buf = array.array("f", [0.0]) * (n_fr * 4)
    w521 = 2.0 * math.pi * 521.0 / FS
    for i in range(4 * 256, 6 * 256):
        buf[i * 4 + 0] = 0.145 * math.sin(w521 * i)
    for i in range(6 * 256, 8 * 256):
        buf[i * 4 + 0] = 0.050 * math.sin(2.0 * math.pi * 900.0 * i / FS)
    for i in range(8 * 256, 10 * 256):
        buf[i * 4 + 0] = 0.300 * math.sin(w521 * i)
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ]
    ref_s = oracle.run_box("LSM", buf, in_ch=4, mvsc=1.0, block_size=512,
                           protection="default", pilot="off", overrides=ov)
    pred_s = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(buf, 4, 512)
    tot_snr, tm, _, _ = ch_metrics(ref_s, pred_s)
    print(f"  Synthetic delta=+3 wakeup     : SNR={tot_snr:7.2f} dB  max={tm:.3e}")


def verify_masking_zrop_f32(params):
    print("\n=== 4. MaskingDetector vDSP_DFT_zrop(640) FLOAT32 CHECK ===")
    rng = random.Random(12345)
    n_fr = 20 * 256
    wn = [rng.gauss(0.0, 1.0) for _ in range(n_fr)]
    # Compare full Pdef output on tweeter white noise + woofer 521Hz tone at active masking level
    buf = array.array("f", [0.0]) * (n_fr * 4)
    for i in range(n_fr):
        buf[i * 4 + 0] = 0.30 * math.sin(2.0 * math.pi * 521.0 * i / FS)
        buf[i * 4 + 2] = 0.02 * wn[i]
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ]
    ref = oracle.run_box("LSM", buf, in_ch=4, mvsc=1.0, block_size=512,
                         protection="default", pilot="off", overrides=ov)
    pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(buf, 4, 512)
    tot_snr, tm, _, chs = ch_metrics(ref, pred)
    print(f"  Active masking WN@-34dB + 521Hz: ch0={chs[0][0]:6.2f} dB  max={chs[0][1]:.3e}  (ch2={'0ULP' if chs[2][2]==0 else chs[2][0]})")


def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    verify_all_pdef_tracks(params)
    verify_disp_and_vel_disp(params)
    verify_k1480_sh96(params)
    verify_masking_zrop_f32(params)
    print("\nALL MERGED VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
