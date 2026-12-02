#!/usr/bin/env python3
"""
Compile all 27 unique Mac speaker tunings (across all 41 AID* + _0/_3 variants),
introspect every AU's public parameter metadata via universal_host -I, and
catalog EVERY unique parameter/enum value across the entire Mac fleet.
"""
import json
import os
import subprocess
from collections import defaultdict

BASE = "/Users/user/gravity/audio_investigation/universal_analysis"
HOST = os.path.join(BASE, "universal_host")
PLANS = os.path.join(BASE, "plans")
INTRO = os.path.join(BASE, "introspect")
RES = os.path.join(BASE, "results")
os.makedirs(PLANS, exist_ok=True)
os.makedirs(INTRO, exist_ok=True)

import sys
sys.path.insert(0, BASE)
from dspg_compiler import compile_aid


def main():
    with open(os.path.join(RES, "fleet_survey.json")) as f:
        survey = json.load(f)

    # Pick one canonical representative per unique strip hash (27 unique strips!)
    # Also ensure AID37 and AID44 and AID36 are included by canonical name
    reps = []
    for sh, members in sorted(survey["unique_strip_hashes"].items(), key=lambda kv: (int(kv[1][0].split("/")[0][3:]), kv[1][0])):
        # Prefer AID37 over AID42, AID36 over AID48, etc. (lowest AID number + general first)
        members_sorted = sorted(members, key=lambda x: (int(x.split("/")[0][3:]), len(x)))
        rep = members_sorted[0]
        aid, sname = rep.split("/")
        reps.append({"hash": sh, "aid": aid, "strip": sname, "all_members": members_sorted})

    print(f"Introspecting all {len(reps)} unique Mac speaker strips...")
    ok = 0
    failed = []
    # Catalogs of enums/modes across the entire fleet
    tone_types = defaultdict(int)
    tone_states = defaultdict(int)
    tone_dyn_modes = defaultdict(int)
    cf_flavors = set()
    cf_os_modes = set()
    cf_algo_vers = set()
    vb_nld_types = set()
    vb_alc_vals = set()
    vb_comp_vals = set()
    xtc_modes = set()
    xtc_custom_dicts = []
    comp_algos = set()
    norm_algos = set()
    new_subtype_samples = {}

    for r in reps:
        aid = r["aid"]
        sname = r["strip"]
        vtag = sname.replace("builtin_speaker_out_", "").replace(".austrip", "")
        key = f"{aid}_{vtag}"
        plan_p = os.path.join(PLANS, f"{key}.json")
        intro_p = os.path.join(INTRO, f"{key}.json")
        plan = compile_aid(aid, sname)
        with open(plan_p, "w") as f:
            json.dump(plan, f, indent=2)

        res = subprocess.run([HOST, "-j", plan_p, "-I", intro_p], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  FAIL {key}: {res.stderr.strip()}")
            failed.append((key, res.stderr.strip()))
            continue
        ok += 1
        with open(intro_p) as f:
            idata = json.load(f)

        # Harvest parameter enums across every box
        for b in idata["boxes"]:
            sub = b["subtype"]
            pmap = {p["id"]: p for p in b["params"]}
            if sub == "tmst":
                for slot in range(50):
                    base = 14 + slot * 10
                    if base in pmap:
                        st = int(round(pmap[base]["val"]))
                        if st & 2:
                            tone_states[st] += 1
                            tp = int(round(pmap[base + 1]["val"]))
                            tone_types[tp] += 1
                            dm = int(round(pmap[base + 8]["val"]))
                            tone_dyn_modes[dm] += 1
            elif sub == "cfrk":
                if 1 in pmap: cf_os_modes.add(int(round(pmap[1]["val"])))
                if 10 in pmap: cf_flavors.add(int(round(pmap[10]["val"])))
                if 23 in pmap: cf_algo_vers.add(int(round(pmap[23]["val"])))
            elif sub == "vben":
                if 0 in pmap: vb_alc_vals.add(int(round(pmap[0]["val"])))
                if 9 in pmap: vb_nld_types.add(int(round(pmap[9]["val"])))
                if 10 in pmap: vb_comp_vals.add(int(round(pmap[10]["val"])))
            elif sub == "axtc":
                if 0 in pmap:
                    xtc_modes.add((int(round(pmap[0]["val"])), round(pmap.get(12, {"val": 0})["val"], 2),
                                   round(pmap.get(14, {"val": 0})["val"], 2), round(pmap.get(18, {"val": 0})["val"], 1)))
            elif sub == "mstk":
                if 70 in pmap: comp_algos.add(int(round(pmap[70]["val"])))
            elif sub == "ldnm":
                if 13 in pmap: norm_algos.add(int(round(pmap[13]["val"])))
            elif sub in ("vrq2", "buzk", "flow", "pchr", "atsp", "spp3", "cdly"):
                if sub not in new_subtype_samples:
                    new_subtype_samples[sub] = {"from": f"{key}/{b['name']}", "in_ch": b["in_ch"], "out_ch": b["out_ch"],
                                                "latency_samp": b["latency_samp"], "n_params": len(b["params"]),
                                                "params": b["params"][:45]}

    print(f"\nIntrospected {ok}/{len(reps)} unique Mac strips cleanly! (failed: {len(failed)})")
    print("\n=== FLEET-WIDE PARAMETER ENUM CATALOG ===")
    print("  AUToneMeister (tmst) enabled filter types (state&2):", dict(sorted(tone_types.items())))
    print("  AUToneMeister (tmst) enabled state flags:           ", dict(sorted(tone_states.items())))
    print("  AUToneMeister (tmst) enabled dyn_modes:             ", dict(sorted(tone_dyn_modes.items())))
    print("  AUControlFreak (cfrk) oversampling modes:           ", sorted(cf_os_modes))
    print("  AUControlFreak (cfrk) saturation flavors:           ", sorted(cf_flavors))
    print("  AUControlFreak (cfrk) algo versions:                ", sorted(cf_algo_vers))
    print("  AUVirtualBass (vben) NLD types:                     ", sorted(vb_nld_types))
    print("  AUVirtualBass (vben) ALC values:                    ", sorted(vb_alc_vals))
    print("  AUVirtualBass (vben) Harmonics Compressor active:   ", sorted(vb_comp_vals))
    print("  AUXTC (axtc) (BypassMode, FIR_ms, GD%, WetMix%):    ", sorted(xtc_modes))
    print("  AUMeisterStueck (mstk) algo versions:               ", sorted(comp_algos))
    print("  AULoudnessNormalizer (ldnm) algo versions:          ", sorted(norm_algos))

    print("\n=== NEW FLEET SUBTYPES (NOT IN AID37) ===")
    for sub, info in sorted(new_subtype_samples.items()):
        print(f"\n  --- {sub} (sample: {info['from']}, {info['in_ch']}->{info['out_ch']}ch, lat={info['latency_samp']:.1f} samp, {info['n_params']} params) ---")
        for p in info["params"][:30]:
            print(f"    [{p['id']:8d}] {p['name']:44s} val={p['val']:10.4g} (min={p['min']:.4g}, max={p['max']:.4g})")

    out = {
        "reps": reps,
        "ok": ok,
        "failed": failed,
        "enums": {
            "tmst_types": dict(sorted(tone_types.items())),
            "tmst_states": dict(sorted(tone_states.items())),
            "tmst_dyn_modes": dict(sorted(tone_dyn_modes.items())),
            "cfrk_os_modes": sorted(cf_os_modes),
            "cfrk_flavors": sorted(cf_flavors),
            "cfrk_algo_vers": sorted(cf_algo_vers),
            "vben_nld_types": sorted(vb_nld_types),
            "vben_alc_vals": sorted(vb_alc_vals),
            "vben_comp_vals": sorted(vb_comp_vals),
            "axtc_modes": [list(x) for x in sorted(xtc_modes)],
            "mstk_algo_vers": sorted(comp_algos),
            "ldnm_algo_vers": sorted(norm_algos),
        },
        "new_subtypes": new_subtype_samples,
    }
    with open(os.path.join(RES, "fleet_enums.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/fleet_enums.json")


if __name__ == "__main__":
    main()
