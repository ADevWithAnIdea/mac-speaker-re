#!/usr/bin/env python3
"""Experiment 5B: Thermal-stress comparison (macOS LSM vs beatdropd ORIG vs BANK18) on sustained loud pink/sine."""
import hashlib
import json
import os
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/safety_analysis"
CORPUS = "/Users/user/gravity/audio_investigation/real_corpus"
MAC_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
BEATDROPD = "/Users/user/gravity/beatdropd/target/release/beatdropd"
AID37_JSON = os.path.join(CORPUS, "AID37.json")
FIXED_JSON = os.path.join(BASE, "captures", "exp5", "AID37_bank18_fixed.json")
CAP = os.path.join(BASE, "captures", "exp5")
RES = os.path.join(BASE, "results")
SR = 48000


def rms_db(x):
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-12)))


def main():
    orig_sha = hashlib.sha256(open(AID37_JSON, "rb").read()).hexdigest()
    fixed_sha = hashlib.sha256(open(FIXED_JSON, "rb").read()).hexdigest()

    # 30-second sustained loud stereo 250 Hz sine @ -3 dBFS (drives woofer hard through full stack!)
    # plus 30-second sustained loud stereo 3000 Hz sine @ -3 dBFS (drives tweeter hard!)
    N = int(30.0 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    out = {}
    for label, freq in [("sustained_250Hz_m3dBFS_30s", 250.0), ("sustained_3000Hz_m3dBFS_30s", 3000.0)]:
        in_p = os.path.join(CAP, f"{label}.f32")
        s = (0.707 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        np.column_stack([s, s]).tofile(in_p)

        mo = os.path.join(CAP, f"{label}_mac_off")
        mn = os.path.join(CAP, f"{label}_mac_on")
        os.makedirs(mo, exist_ok=True); os.makedirs(mn, exist_ok=True)
        subprocess.run([MAC_HOST, "-v", "1.0", "-P", "off", "-q", "off", "-c", "2", "-T", mo, in_p], check=True, capture_output=True)
        subprocess.run([MAC_HOST, "-v", "1.0", "-P", "default", "-q", "off", "-c", "2", "-T", mn, in_p], check=True, capture_output=True)
        mac_off = np.fromfile(os.path.join(mo, "10_LSM.f32"), dtype="<f4").reshape(-1, 4)
        mac_on = np.fromfile(os.path.join(mn, "10_LSM.f32"), dtype="<f4").reshape(-1, 4)

        b_off_p = os.path.join(CAP, f"{label}_bd_off.f32")
        b_orig_p = os.path.join(CAP, f"{label}_bd_orig.f32")
        b_fix_p = os.path.join(CAP, f"{label}_bd_fix.f32")
        subprocess.run([BEATDROPD, "--render", in_p, b_off_p, "--config", AID37_JSON, "--expected-sha256", orig_sha, "--acoustic-id", "37", "--mvsc", "1.0", "--protection-off"], check=True, capture_output=True)
        subprocess.run([BEATDROPD, "--render", in_p, b_orig_p, "--config", AID37_JSON, "--expected-sha256", orig_sha, "--acoustic-id", "37", "--mvsc", "1.0"], check=True, capture_output=True)
        subprocess.run([BEATDROPD, "--render", in_p, b_fix_p, "--config", FIXED_JSON, "--expected-sha256", fixed_sha, "--acoustic-id", "37", "--mvsc", "1.0"], check=True, capture_output=True)
        bd_off = np.fromfile(b_off_p, dtype="<f4").reshape(-1, 4)
        bd_orig = np.fromfile(b_orig_p, dtype="<f4").reshape(-1, 4)
        bd_fix = np.fromfile(b_fix_p, dtype="<f4").reshape(-1, 4)

        ch_eval = 0 if freq < 1000 else 2
        res_item = {}
        for name, ref, tst, d in [
            ("macos_lsm", mac_off, mac_on, 0),
            ("beatdropd_orig", bd_off, bd_orig, 160),
            ("beatdropd_bank18", bd_off, bd_fix, 160),
        ]:
            a = ref[:-d] if d > 0 else ref
            b = tst[d:] if d > 0 else tst
            snaps = {}
            for ts in [1, 3, 6, 10, 15, 20, 29]:
                sl = slice((ts - 1) * SR, ts * SR)
                snaps[f"{ts}s"] = round(rms_db(b[sl, ch_eval]) - rms_db(a[sl, ch_eval]), 3)
            res_item[name] = {
                "overall_ch_att_db": [round(rms_db(b[:, c]) - rms_db(a[:, c]), 3) for c in range(4)],
                "timeline_db": snaps,
            }
        out[label] = res_item
        print(f"\n=== {label} (eval ch={ch_eval}) ===")
        for k, v in res_item.items():
            print(f"  {k:18s}: ch={v['overall_ch_att_db']} | timeline={v['timeline_db']}")

        # Clean up large raw files
        for d in (mo, mn):
            for fn in os.listdir(d): os.remove(os.path.join(d, fn))
        for p in (in_p, b_off_p, b_orig_p, b_fix_p): os.remove(p)

    with open(os.path.join(RES, "05b_thermal_stress_compare.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
