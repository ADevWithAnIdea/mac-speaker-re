#!/usr/bin/env python3
"""Experiment E Analysis: Phase-by-Phase 1-Hour (3,600 s) Torture Summary (macOS vs beatdropd)."""
import csv
import json
import math
import os
import numpy as np

RES_DIR = "/Users/user/gravity/audio_investigation/safety_deep/results"
OUT_JSON = os.path.join(RES_DIR, "expE_one_hour_summary.json")

PHASE_NAMES = {
    1: "1: Magnet Pre-Soak (0-10m)",
    2: "2: Tweeter Burnout (10-15m)",
    3: "3: Woofer Resonance & Xmax (15-20m)",
    4: "4: Lookahead & Ballistic Sync (20-25m)",
    5: "5: Multiband IM & Masking (25-30m)",
    6: "6: Stereo XTC & DC/Infra (30-35m)",
    7: "7: Cooldown-Recovery Ambush (35-45m)",
    8: "8: Worst-Case Composite Finale (45-60m)",
}


def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def summarize_run(path, ch_labels):
    rows = load_csv(path)
    nch = len(ch_labels)
    out = {"path": path, "seconds": len(rows), "overall": {}, "phases": {}}

    def agg(sub):
        d = {"n_sec": len(sub)}
        if "lsm_model_pwr" in sub[0]:
            d["max_lsm_model_pwr_w"] = round(max(r["lsm_model_pwr"] for r in sub), 3)
            d["max_lsm_health"] = int(max(r["lsm_health"] for r in sub))
        for c, lbl in enumerate(ch_labels):
            tc_c = np.array([r[f"tc_cold_{c}"] for r in sub])
            tm_c = np.array([r[f"tm_cold_{c}"] for r in sub])
            tc_h = np.array([r[f"tc_hot_{c}"] for r in sub])
            tm_h = np.array([r[f"tm_hot_{c}"] for r in sub])
            pc = np.array([r[f"p_cold_{c}"] for r in sub])
            ph = np.array([r[f"p_hot_{c}"] for r in sub])
            xp = np.array([r[f"x_pct_{c}"] for r in sub])
            vp = np.array([r[f"v_pk_{c}"] for r in sub])
            pk = np.array([r[f"out_pk_{c}"] for r in sub])
            rms = np.array([r[f"out_rms_{c}"] for r in sub])
            gdb = np.array([r[f"gain_db_{c}"] for r in sub])
            in_rms = np.array([r[f"in_rms_{c}"] for r in sub])
            act = in_rms > 1e-4
            d[lbl] = {
                "mean_out_rms": round(float(np.mean(rms)), 5),
                "max_out_pk": round(float(np.max(pk)), 5),
                "mean_gain_db": round(float(np.mean(gdb[act])) if np.any(act) else 0.0, 3),
                "min_gain_db": round(float(np.min(gdb[act])) if np.any(act) else 0.0, 3),
                "mean_p_cold_w": round(float(np.mean(pc)), 4),
                "max_p_cold_w": round(float(np.max(pc)), 4),
                "mean_p_hot_w": round(float(np.mean(ph)), 4),
                "max_tc_cold_c": round(float(np.max(tc_c)), 2),
                "mean_tc_cold_c": round(float(np.mean(tc_c)), 2),
                "max_tm_cold_c": round(float(np.max(tm_c)), 2),
                "max_tc_hot_c": round(float(np.max(tc_h)), 2),
                "max_tm_hot_c": round(float(np.max(tm_h)), 2),
                "sec_tc_cold_gt_120": int(np.sum(tc_c > 120.0)),
                "sec_tc_cold_gt_135": int(np.sum(tc_c > 135.0)),
                "sec_tc_cold_gt_150": int(np.sum(tc_c > 150.0)),
                "sec_tc_hot_gt_135": int(np.sum(tc_h > 135.0)),
                "max_x_pct_xmax": round(float(np.max(xp)), 2),
                "p99_x_pct_xmax": round(float(np.percentile(xp, 99)), 2),
                "sec_x_gt_100pct": int(np.sum(xp > 100.0)),
                "max_v_pk_ms": round(float(np.max(vp)), 4),
                "p99_v_pk_ms": round(float(np.percentile(vp, 99)), 4),
            }
        return d

    out["overall"] = agg(rows)
    for ph in range(1, 9):
        sub = [r for r in rows if int(r["phase"]) == ph]
        if sub:
            out["phases"][str(ph)] = agg(sub)
    return out


def main():
    runs = {
        "macos_full_aid37": (os.path.join(RES_DIR, "torture_macos_full_aid37.csv"), ["lw", "rw", "lt", "rt"]),
        "beatdropd_full_aid37": (os.path.join(RES_DIR, "torture_beatdropd_full_aid37.csv"), ["lw", "rw", "lt", "rt"]),
        "macos_lsm_direct_aid37": (os.path.join(RES_DIR, "torture_macos_lsm_aid37.csv"), ["lw", "rw", "lt", "rt"]),
        "beatdropd_safety_direct_aid37": (os.path.join(RES_DIR, "torture_beatdropd_safety_aid37.csv"), ["lw", "rw", "lt", "rt"]),
        "macos_lsm_direct_aid44": (os.path.join(RES_DIR, "torture_macos_lsm_aid44.csv"), ["l", "r"]),
    }
    summary = {}
    for name, (p, lbls) in runs.items():
        if not os.path.exists(p):
            print(f"MISSING: {p}")
            continue
        s = summarize_run(p, lbls)
        summary[name] = s
        ov = s["overall"]
        print(f"\n================ {name} ({s['seconds']} s) ================")
        for ch in lbls:
            c = ov[ch]
            print(f"  {ch:3s}: maxTc_cold={c['max_tc_cold_c']:6.1f}C (hot={c['max_tc_hot_c']:6.1f}C) maxTm={c['max_tm_cold_c']:5.1f}C | >135C={c['sec_tc_cold_gt_135']:4d}s (>150C={c['sec_tc_cold_gt_150']:4d}s) | maxX={c['max_x_pct_xmax']:6.1f}% (>100%={c['sec_x_gt_100pct']:4d}s) | maxV={c['max_v_pk_ms']:.4f}m/s | maxPk={c['max_out_pk']:.4f} | meanG={c['mean_gain_db']:+6.2f}dB minG={c['min_gain_db']:+6.2f}dB")

    # Side-by-side phase table: macOS Full AID37 vs beatdropd Full AID37
    if "macos_full_aid37" in summary and "beatdropd_full_aid37" in summary:
        print("\n=== SIDE-BY-SIDE FULL 10-STAGE AID37 (macOS vs beatdropd) BY PHASE ===")
        for ph in range(1, 9):
            m = summary["macos_full_aid37"]["phases"][str(ph)]
            b = summary["beatdropd_full_aid37"]["phases"][str(ph)]
            print(f"  {PHASE_NAMES[ph]}")
            print(f"    macOS LW: Tc={m['lw']['max_tc_cold_c']:5.1f}C (hot {m['lw']['max_tc_hot_c']:5.1f}) Tm={m['lw']['max_tm_cold_c']:5.1f}C X={m['lw']['max_x_pct_xmax']:5.1f}% V={m['lw']['max_v_pk_ms']:.3f}m/s G={m['lw']['mean_gain_db']:+5.2f}dB | LT: Tc={m['lt']['max_tc_cold_c']:5.1f}C (hot {m['lt']['max_tc_hot_c']:5.1f}) Tm={m['lt']['max_tm_cold_c']:5.1f}C G={m['lt']['mean_gain_db']:+5.2f}dB")
            print(f"    bdrop LW: Tc={b['lw']['max_tc_cold_c']:5.1f}C (hot {b['lw']['max_tc_hot_c']:5.1f}) Tm={b['lw']['max_tm_cold_c']:5.1f}C X={b['lw']['max_x_pct_xmax']:5.1f}% V={b['lw']['max_v_pk_ms']:.3f}m/s G={b['lw']['mean_gain_db']:+5.2f}dB | LT: Tc={b['lt']['max_tc_cold_c']:5.1f}C (hot {b['lt']['max_tc_hot_c']:5.1f}) Tm={b['lt']['max_tm_cold_c']:5.1f}C G={b['lt']['mean_gain_db']:+5.2f}dB")

    if "macos_lsm_direct_aid37" in summary and "beatdropd_safety_direct_aid37" in summary:
        print("\n=== SIDE-BY-SIDE DIRECT SAFETY CORE AID37 (macOS LSM vs beatdropd SafetyEngine) BY PHASE ===")
        for ph in range(1, 9):
            m = summary["macos_lsm_direct_aid37"]["phases"][str(ph)]
            b = summary["beatdropd_safety_direct_aid37"]["phases"][str(ph)]
            print(f"  {PHASE_NAMES[ph]}")
            print(f"    macOS LSM LW: Tc={m['lw']['max_tc_cold_c']:5.1f}C X={m['lw']['max_x_pct_xmax']:6.1f}% V={m['lw']['max_v_pk_ms']:.3f}m/s G={m['lw']['mean_gain_db']:+6.2f}dB | LT: Tc={m['lt']['max_tc_cold_c']:6.1f}C (hot {m['lt']['max_tc_hot_c']:5.1f}C) minG={m['lt']['min_gain_db']:+6.2f}dB")
            print(f"    bdrop SAF LW: Tc={b['lw']['max_tc_cold_c']:5.1f}C X={b['lw']['max_x_pct_xmax']:6.1f}% V={b['lw']['max_v_pk_ms']:.3f}m/s G={b['lw']['mean_gain_db']:+6.2f}dB | LT: Tc={b['lt']['max_tc_cold_c']:6.1f}C (hot {b['lt']['max_tc_hot_c']:5.1f}C) minG={b['lt']['min_gain_db']:+6.2f}dB")

    with open(OUT_JSON, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
