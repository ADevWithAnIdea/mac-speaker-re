#!/usr/bin/env python3
"""
Stage-isolated (teacher-forced) accuracy breakdown across 5 distinct Mac
architectures: AID37 (4ch M4/M5 Air 13"), AID44 (2ch MacBook Neo),
AID28 (6ch MBP 14"), AID21 (6ch Air 15"), AID36 (1ch Mac mini)
on held-out music_synth.wav at mvsc=1.0 and 0.5.
"""
import json
import os
import plistlib
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/universal_analysis"
HOST = os.path.join(BASE, "universal_host")
PLANS = os.path.join(BASE, "plans")
RES = os.path.join(BASE, "results")
STIM = "/Users/user/gravity/audio_investigation/stage_analysis/stimuli/music_synth.wav"

import sys
sys.path.insert(0, BASE)
from benchmark_fleet import read_wav_f32, eval_pair
import universal_engine as ue


def eval_stage_isolated(key, mvsc, mvol):
    plan = json.load(open(os.path.join(PLANS, f"{key}.json")))
    tdir = os.path.join(BASE, "probes", f"iso_taps_{key}_v{int(mvsc*100)}")
    os.makedirs(tdir, exist_ok=True)
    extra = []
    for s in plan["steps"]:
        if s["kind"] == "au" and s["au_sub"] == "spp3":
            extra += ["-p", f"{s['name']}:0=0", "-p", f"{s['name']}:1=0"]
    subprocess.run([HOST, "-j", os.path.join(PLANS, f"{key}.json"),
                    "-v", str(mvsc), "-g", str(mvol), "-P", "off", "-q", "off"] + extra + ["-T", tdir, STIM], check=True)

    # Load all real AU taps
    strip_pl = plistlib.load(open(plan["strip_path"], "rb"))
    eff_by_name = {e["displayname"]: e for e in strip_pl["strips"][0]["effects"]}
    params_by_box = {}
    ap_by_box = {}
    for s in plan["steps"]:
        if s["kind"] == "au":
            ap = eff_by_name.get(s["name"], {}).get("aupreset", {})
            ap_by_box[s["name"]] = ap
            params_by_box[s["name"]] = ue.parse_aupreset_global_params(ap)
    for wgp in plan["wire_graph_params"]:
        gp, bn, pid = wgp["graph_param"], wgp["box"], wgp["param_id"]
        if bn in params_by_box:
            if gp == "mvsc": params_by_box[bn][pid] = mvsc
            elif gp == "mvol": params_by_box[bn][pid] = mvol
            elif gp == "mmut": params_by_box[bn][pid] = 0.0
    for s in plan["steps"]:
        if s["kind"] == "au" and s["au_sub"] == "volt":
            _, gdb = ue.run_volt(np.zeros((1, 1)), params_by_box[s["name"]], mvsc, 0.0)
            for wp in plan["wire_params"]:
                if wp["src_box"] == s["name"] and wp["src_param"] == 100 and wp["dst_box"] in params_by_box:
                    params_by_box[wp["dst_box"]][wp["dst_param"]] = gdb

    # Run graph teacher-forced: after each AU step, compare pred vs real tap, then inject real tap into downstream buffer!
    x_in = read_wav_f32(STIM)
    dbgn_gain = {s["name"]: s.get("static_gain_db", 0.0) for s in plan["steps"] if s["kind"] == "dbgn"}
    for wgp in plan["wire_graph_params"]:
        if wgp["graph_param"] == "mvol" and wgp["box"] in dbgn_gain and wgp["param_id"] == 0:
            dbgn_gain[wgp["box"]] = mvol

    bufs = [None] * plan["n_bufs"]
    bufs[plan["in_buf"]] = x_in.astype(np.float64)
    tap_idx = 1
    out_rows = []
    for s in plan["steps"]:
        if not s["out_bufs"]: continue
        k, nm = s["kind"], s["name"]
        if k == "nfnp": bufs[s["out_bufs"][0]] = np.where(np.isfinite(bufs[s["in_bufs"][0]]), bufs[s["in_bufs"][0]], 0.0)
        elif k == "split":
            for p, ob in enumerate(s["out_bufs"]): bufs[ob] = bufs[s["in_bufs"][0]][:, p:p+1].copy()
        elif k == "join": bufs[s["out_bufs"][0]] = np.hstack([bufs[ib] for ib in s["in_bufs"]])
        elif k == "sum": bufs[s["out_bufs"][0]] = sum(bufs[ib] for ib in s["in_bufs"]) / float(len(s["in_bufs"]))
        elif k == "dbgn": bufs[s["out_bufs"][0]] = bufs[s["in_bufs"][0]] * (10.0 ** (dbgn_gain[nm] / 20.0))
        elif k in ("reblocker", "srlconverter"): bufs[s["out_bufs"][0]] = bufs[s["in_bufs"][0]].copy()
        elif k == "au":
            x = bufs[s["in_bufs"][0]]
            sub, pm, ap = s["au_sub"], params_by_box[nm], ap_by_box[nm]
            if s.get("bypass", 0): y = x.copy()
            elif sub == "tmst": y = ue.run_tmst(x, pm, pm.get(3, mvsc))
            elif sub == "axtc": y = ue.run_axtc(x, pm, ap)
            elif sub == "vrq2": y = ue.run_vrq2(x, ap, pm.get(5, mvsc))
            elif sub == "volt": y, _ = ue.run_volt(x, pm, pm.get(4, mvsc), 0.0)
            elif sub == "vben": y = ue.run_vben(x, pm)
            elif sub == "ldnm": y = ue.run_ldnm(x, pm)
            elif sub == "mstk": y = ue.run_mstk(x, pm)
            elif sub == "cfrk": y = ue.run_cfrk(x, pm)
            elif sub == "lsm2": y = ue.run_lsm2(x, pm)
            elif sub == "pchr": y = ue.run_pchr(x, pm)
            elif sub == "cdly": y = ue.run_cdly(x, pm)
            elif sub == "buzk": y = ue.run_buzk(x, pm)
            elif sub == "flow": y = ue.run_flow(x, pm)
            else: y = x.copy()

            tpath = os.path.join(tdir, f"{tap_idx:02d}_{nm}.f32")
            ref = np.fromfile(tpath, dtype=np.float32).reshape(-1, s["out_ch"]).astype(np.float64)
            m = eval_pair(y, ref)
            out_rows.append({"stage": f"{tap_idx:02d}_{nm}", "sub": sub, "ch": s["out_ch"], **m})
            bufs[s["out_bufs"][0]] = ref  # teacher-force real tap!
            tap_idx += 1
    return out_rows


def main():
    all_out = {}
    for key in ["AID37_general", "AID44_general", "AID28_general", "AID21_general", "AID36_general"]:
        rows = eval_stage_isolated(key, 1.0, 0.0)
        all_out[key] = rows
        print(f"\n=== {key} (music_synth v=1.0, 100% parameter-driven STAGE-ISOLATED) ===")
        for r in rows:
            print(f"  {r['stage']:20s} ({r['sub']:4s} {r['ch']}ch): SNR={r['snr_dB']:+7.2f} dB  1/3m={r['oct3_mean_dB']:6.4f} dB (max={r['oct3_max_dB']:6.4f} dB)")
    with open(os.path.join(RES, "stage_isolated_5archs.json"), "w") as f:
        json.dump(all_out, f, indent=2)
    print("\nSaved results/stage_isolated_5archs.json")


if __name__ == "__main__":
    main()
