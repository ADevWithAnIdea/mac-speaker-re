#!/usr/bin/env python3
"""Experiment 5: Side-by-side comparison of macOS LSM (-P default) vs beatdropd SafetyEngine on 5 loud tracks."""
import hashlib
import json
import math
import os
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/safety_analysis"
CORPUS = "/Users/user/gravity/audio_investigation/real_corpus"
MAC_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
SAFETY_HOST = os.path.join(BASE, "safety_host")
BEATDROPD = "/Users/user/gravity/beatdropd/target/release/beatdropd"
AID37_JSON = os.path.join(CORPUS, "AID37.json")
CAP = os.path.join(BASE, "captures", "exp5")
RES = os.path.join(BASE, "results")
os.makedirs(CAP, exist_ok=True)
SR = 48000

TRACKS = [
    ("17_electronic_techno_1", "17_electronic_techno_1_cantigasAntigas_sao_LANG_cantigasAntigas_sao_LANGremix_VAud.f32"),
    ("18_electronic_techno_2", "18_electronic_techno_2_camix05_01-Opa-Nakurilah.f32"),
    ("19_electronic_dub_bass_1", "19_electronic_dub_bass_1_gt370BoxingDaySpecial_1.ConsistencyNature-ShareMyShivers.f32"),
    ("20_electronic_dub_bass_2", "20_electronic_dub_bass_2_gt119NoSmile-Suicidemech_4.PieceOfShit.f32"),
    ("25_hiphop_beats_1", "25_hiphop_beats_1_innocent-darkness-embers_01_-_Ember_1.f32"),
]


def rms_db(x):
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-12)))


def block_gain_stats(ref_off, test_on, delay_diff=0):
    """Compare protection-ON output against protection-OFF baseline (same pipeline).
    Returns overall RMS attenuation (dB), per-second attenuation curve, peak attenuation, and band attenuation."""
    n = min(len(ref_off), len(test_on))
    a = ref_off[:n].astype(np.float64)
    b = test_on[:n].astype(np.float64)
    if delay_diff > 0:
        a = a[:-delay_diff]
        b = b[delay_diff:]
    elif delay_diff < 0:
        d = -delay_diff
        a = a[d:]
        b = b[:-d]

    per_ch_rms_diff = [round(rms_db(b[:, c]) - rms_db(a[:, c]), 3) for c in range(4)]
    per_ch_peak_on = [round(float(np.max(np.abs(b[:, c]))), 4) for c in range(4)]
    per_ch_peak_off = [round(float(np.max(np.abs(a[:, c]))), 4) for c in range(4)]

    # 1-second windowed attenuation on woofer ch0 and tweeter ch2
    sec_w, sec_t = [], []
    step = SR
    for s in range(0, len(a) - step + 1, step):
        ra_w = rms_db(a[s : s + step, 0]); rb_w = rms_db(b[s : s + step, 0])
        ra_t = rms_db(a[s : s + step, 2]); rb_t = rms_db(b[s : s + step, 2])
        sec_w.append(round(rb_w - ra_w, 3) if ra_w > -50 else 0.0)
        sec_t.append(round(rb_t - ra_t, 3) if ra_t > -50 else 0.0)

    # Spectral attenuation on woofer ch0 across 4 bands (40-160, 160-400, 400-1000, 1000-4000 Hz)
    nfft = 1 << 16
    win = np.hanning(nfft)
    hop = nfft // 2
    pa = np.zeros(nfft // 2 + 1)
    pb = np.zeros(nfft // 2 + 1)
    for s in range(0, len(a) - nfft, hop):
        pa += np.abs(np.fft.rfft(a[s : s + nfft, 0] * win)) ** 2
        pb += np.abs(np.fft.rfft(b[s : s + nfft, 0] * win)) ** 2
    ff = np.fft.rfftfreq(nfft, 1.0 / SR)
    band_att = {}
    for blbl, f0, f1 in [("40-160Hz", 40, 160), ("160-400Hz", 160, 400), ("400-1kHz", 400, 1000), ("1-4kHz", 1000, 4000)]:
        m = (ff >= f0) & (ff < f1)
        band_att[blbl] = round(float(10.0 * np.log10(max(np.sum(pb[m]), 1e-20) / max(np.sum(pa[m]), 1e-20))), 3)

    return {
        "rms_att_db_ch": per_ch_rms_diff,
        "peak_off_ch": per_ch_peak_off,
        "peak_on_ch": per_ch_peak_on,
        "max_1s_att_w_db": round(min(sec_w), 3) if sec_w else 0.0,
        "end_1s_att_w_db": sec_w[-1] if sec_w else 0.0,
        "max_1s_att_t_db": round(min(sec_t), 3) if sec_t else 0.0,
        "woofer_band_att_db": band_att,
        "sec_w_att_db": sec_w,
    }


def make_fixed_aid37_json(out_path):
    """Create a diagnostic copy of AID37.json with:
    1) Woofer thermal bank fixed from bank20 (54.22/53.61 K/W) -> bank18 (32.1/20.0 K/W, tau=4.7/66.5s)
    2) uncalibrated_margin_c = 0.0 (matching Apple's ambient=50C, soft=120C, hard=135C)
    3) All 4 channels in link_group 0 (matching Apple's LinkSlowGainsAcrossChannels=1)."""
    cfg = json.load(open(AID37_JSON))
    for d in cfg["safety"]["drivers"]:
        if d["name"] in ("lw", "rw"):
            d["thermal"]["r_coil_k_per_w"] = 32.1
            d["thermal"]["tau_coil_s"] = 4.7
            d["thermal"]["r_magnet_k_per_w"] = 20.0
            d["thermal"]["tau_magnet_s"] = 66.5
            d["thermal"]["alpha_20c"] = 0.0037004
        d["calibration_bounds"]["uncalibrated_margin_c"] = 0.0
        d["link_group"] = 0
    raw = json.dumps(cfg, indent=2).encode()
    with open(out_path, "wb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def run_safety_isolated_lsm(in_4ch_path, out_path, params):
    cmd = [SAFETY_HOST, "-a", "AID37", "-c", "4", "-q", "off", "-i", in_4ch_path, "-o", out_path]
    for p in params:
        cmd += ["-p", p]
    subprocess.run(cmd, check=True, capture_output=True)
    return np.fromfile(out_path, dtype="<f4").reshape(-1, 4)


def main():
    orig_sha = hashlib.sha256(open(AID37_JSON, "rb").read()).hexdigest()
    fixed_json = os.path.join(CAP, "AID37_bank18_fixed.json")
    fixed_sha = make_fixed_aid37_json(fixed_json)

    # Also synthesize a 60-second concatenated loud-bass torture track (3x 20s electronic/dub tracks back-to-back)
    torture_path = os.path.join(CAP, "60s_loud_bass_torture.f32")
    parts = [np.fromfile(os.path.join(CORPUS, "f32_48k", fn), dtype="<f4")
             for _, fn in [TRACKS[0], TRACKS[2], TRACKS[3]]]
    np.concatenate(parts).tofile(torture_path)

    test_items = [(tid, os.path.join(CORPUS, "f32_48k", fn)) for tid, fn in TRACKS]
    test_items.append(("60s_loud_bass_torture", torture_path))

    results = {"aid37_orig_sha256": orig_sha, "aid37_fixed_sha256": fixed_sha, "tracks": []}

    print("=== Experiment 5: macOS LSM (-P default) vs beatdropd SafetyEngine (mvsc = 1.0) ===")
    for tid, in_f32 in test_items:
        tdir = os.path.join(CAP, tid)
        os.makedirs(tdir, exist_ok=True)
        mac_off_dir = os.path.join(tdir, "mac_off")
        mac_on_dir = os.path.join(tdir, "mac_on")
        os.makedirs(mac_off_dir, exist_ok=True)
        os.makedirs(mac_on_dir, exist_ok=True)

        # 1. macOS host: protection OFF vs protection DEFAULT (mvsc=1.0, pilot=off)
        subprocess.run([MAC_HOST, "-v", "1.0", "-P", "off", "-q", "off", "-c", "2", "-T", mac_off_dir, in_f32],
                       check=True, capture_output=True)
        subprocess.run([MAC_HOST, "-v", "1.0", "-P", "default", "-q", "off", "-c", "2", "-T", mac_on_dir, in_f32],
                       check=True, capture_output=True)

        mac_off = np.fromfile(os.path.join(mac_off_dir, "10_LSM.f32"), dtype="<f4").reshape(-1, 4)
        mac_on = np.fromfile(os.path.join(mac_on_dir, "10_LSM.f32"), dtype="<f4").reshape(-1, 4)
        mac_stats = block_gain_stats(mac_off, mac_on, delay_diff=0)

        # 1B. Decompose WHICH macOS LSM mechanism fired on the exact 09_ControlFreak tap!
        cf_tap = os.path.join(mac_off_dir, "09_ControlFreak.f32")
        mech_decomp = {}
        for mname, mparams in [
            ("thermal_only", ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=0", "1048583=0", "1048584=1"]),
            ("velocity_only", ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=1", "1048583=0", "1048584=0"]),
            ("peak_only", ["1=0", "1048579=1", "1048580=1", "1048581=0", "1048582=0", "1048583=0", "1048584=0"]),
        ]:
            tmp_out = os.path.join(tdir, f"lsm_{mname}.f32")
            y = run_safety_isolated_lsm(cf_tap, tmp_out, mparams)
            st = block_gain_stats(mac_off, y, delay_diff=0)
            mech_decomp[mname] = {
                "rms_att_db_ch": st["rms_att_db_ch"],
                "max_1s_att_w_db": st["max_1s_att_w_db"],
                "woofer_band_att_db": st["woofer_band_att_db"],
            }
            os.remove(tmp_out)

        # 2. beatdropd: protection OFF vs protection ON (original AID37.json) vs protection ON (bank18 fixed!)
        bd_off_p = os.path.join(tdir, "bd_off.f32")
        bd_on_p = os.path.join(tdir, "bd_on_orig.f32")
        bd_fix_p = os.path.join(tdir, "bd_on_fixed.f32")

        subprocess.run([BEATDROPD, "--render", in_f32, bd_off_p, "--config", AID37_JSON,
                        "--expected-sha256", orig_sha, "--acoustic-id", "37", "--mvsc", "1.0", "--protection-off"],
                       check=True, capture_output=True)
        subprocess.run([BEATDROPD, "--render", in_f32, bd_on_p, "--config", AID37_JSON,
                        "--expected-sha256", orig_sha, "--acoustic-id", "37", "--mvsc", "1.0"],
                       check=True, capture_output=True)
        subprocess.run([BEATDROPD, "--render", in_f32, bd_fix_p, "--config", fixed_json,
                        "--expected-sha256", fixed_sha, "--acoustic-id", "37", "--mvsc", "1.0"],
                       check=True, capture_output=True)

        bd_off = np.fromfile(bd_off_p, dtype="<f4").reshape(-1, 4)
        bd_on = np.fromfile(bd_on_p, dtype="<f4").reshape(-1, 4)
        bd_fix = np.fromfile(bd_fix_p, dtype="<f4").reshape(-1, 4)

        # Note: beatdropd SafetyEngine adds lookahead_samples=160 delay when protection is ON vs OFF!
        bd_orig_stats = block_gain_stats(bd_off, bd_on, delay_diff=160)
        bd_fix_stats = block_gain_stats(bd_off, bd_fix, delay_diff=160)

        # Clean up multi-MB intermediate taps (keep summary JSON!)
        for d in (mac_off_dir, mac_on_dir):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
        for p in (bd_off_p, bd_on_p, bd_fix_p):
            os.remove(p)

        entry = {
            "track": tid,
            "macos_lsm_default": mac_stats,
            "macos_lsm_decomposition": mech_decomp,
            "beatdropd_orig_aid37": bd_orig_stats,
            "beatdropd_bank18_fixed": bd_fix_stats,
        }
        results["tracks"].append(entry)
        print(f"\n  [{tid}]")
        print(f"    macOS LSM (-P def)  : ch_att={mac_stats['rms_att_db_ch']} dB | max1s_W={mac_stats['max_1s_att_w_db']} dB | end1s_W={mac_stats['end_1s_att_w_db']} dB | bands={mac_stats['woofer_band_att_db']}")
        print(f"      -> decomp (W ch0) : thermal={mech_decomp['thermal_only']['rms_att_db_ch'][0]} dB | velocity={mech_decomp['velocity_only']['rms_att_db_ch'][0]} dB (bands={mech_decomp['velocity_only']['woofer_band_att_db']}) | peak={mech_decomp['peak_only']['rms_att_db_ch'][0]} dB")
        print(f"    beatdropd (ORIG)    : ch_att={bd_orig_stats['rms_att_db_ch']} dB | max1s_W={bd_orig_stats['max_1s_att_w_db']} dB | end1s_W={bd_orig_stats['end_1s_att_w_db']} dB | bands={bd_orig_stats['woofer_band_att_db']}")
        print(f"    beatdropd (BANK18)  : ch_att={bd_fix_stats['rms_att_db_ch']} dB | max1s_W={bd_fix_stats['max_1s_att_w_db']} dB | end1s_W={bd_fix_stats['end_1s_att_w_db']} dB | bands={bd_fix_stats['woofer_band_att_db']}")

    os.remove(torture_path)
    out_json = os.path.join(RES, "05_lsm_vs_beatdropd.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
