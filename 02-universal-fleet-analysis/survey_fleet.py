#!/usr/bin/env python3
"""
Clean-room fleet survey of all 41 AID* speaker tuning directories in
/System/Library/Audio/Tunings/.
Reads ONLY tuning data files (.dspg, .austrip, .propstrip, .plist).
Saves full structured inventory to results/fleet_survey.json.
"""
import glob
import hashlib
import json
import os
import plistlib
import re
import struct
from collections import defaultdict

BASE = "/Users/user/gravity/audio_investigation/universal_analysis"
TUNINGS = "/System/Library/Audio/Tunings"
RES = os.path.join(BASE, "results")


def fourcc(n):
    if isinstance(n, str):
        return n
    try:
        return struct.pack(">I", int(n)).decode("ascii", errors="replace")
    except Exception:
        return str(n)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def parse_dspg(path):
    with open(path, "r", errors="replace") as f:
        text = f.read()
    macros = {}
    for m in re.finditer(r"\[def\s+(\w+)\s+([^\]]+)\]", text):
        macros[m.group(1)] = m.group(2).strip()
    boxes = []
    for m in re.finditer(r"^\s*box\s+(\S+)\s+(?:\(([^)]+)\)|(\S+))\s+(\d+)\s+(\d+)", text, re.M):
        name = m.group(1)
        spec = (m.group(2) or m.group(3)).strip()
        boxes.append({"name": name, "spec": spec, "in": int(m.group(4)), "out": int(m.group(5))})
    bindings = []
    for m in re.finditer(r"^\s*wireGraphParam\s+(\S+)\s+\(([^)]+)\)", text, re.M):
        bindings.append({"param": m.group(1), "target": m.group(2).strip()})
    props = []
    for m in re.finditer(r"^\s*wireGraphProperty\s+(\S+)\s+\(([^)]+)\)", text, re.M):
        props.append({"prop": m.group(1), "target": m.group(2).strip()})
    return {"macros": macros, "boxes": boxes, "bindings": bindings, "props": props}


def decode_aupreset_params(data_bytes):
    """
    Standard CoreAudio AUPreset 'data' blob: big-endian sequence of
    header (uint32 scope_or_ver, uint32 count) + count * (uint32 paramID, float32 val)
    or CoreAudio AUState blob. We inspect its structure cleanly as data.
    """
    # Let's not assume binary layout until verified; instead we'll verify exact params via public AU API!
    return len(data_bytes) if isinstance(data_bytes, (bytes, bytearray)) else 0


def main():
    aids = sorted(glob.glob(os.path.join(TUNINGS, "AID*")), key=lambda p: int(os.path.basename(p)[3:]))
    fleet = {}
    unique_subtypes = defaultdict(set)
    unique_topologies = defaultdict(list)
    unique_strip_hashes = defaultdict(list)
    all_strip_variants = set()

    print(f"Surveying {len(aids)} AID directories...")
    for aid_dir in aids:
        aid = os.path.basename(aid_dir)
        dsp_dir = os.path.join(aid_dir, "DSP")
        if not os.path.isdir(dsp_dir):
            fleet[aid] = {"has_dsp": False}
            continue

        graphs = sorted(glob.glob(os.path.join(dsp_dir, "Graphs", "builtin_speaker_out*.dspg")))
        strips = sorted(glob.glob(os.path.join(dsp_dir, "Strips", "builtin_speaker_out*.austrip")))
        propstrips = sorted(glob.glob(os.path.join(dsp_dir, "Strips", "builtin_speaker_out*.propstrip")))
        flow_plists = sorted(glob.glob(os.path.join(dsp_dir, "Strips", "*flow*.plist")))

        # Exclude diagnostic/raw from main analysis, track separately
        main_graphs = [g for g in graphs if not g.endswith("_raw.dspg")]
        main_strips = [s for s in strips if "diagnostic" not in os.path.basename(s)]

        g_info = {}
        for gp in main_graphs:
            gname = os.path.basename(gp)
            parsed = parse_dspg(gp)
            ghash = sha256_file(gp)[:12]
            g_info[gname] = {
                "sha256_12": ghash,
                "numChansIn": parsed["macros"].get("numChansIn"),
                "numChansOut": parsed["macros"].get("numChansOut"),
                "boxes": parsed["boxes"],
                "bindings": parsed["bindings"],
            }
            box_sig = (parsed["macros"].get("numChansIn"), parsed["macros"].get("numChansOut"),
                       tuple((b["name"], b["spec"]) for b in parsed["boxes"]))
            unique_topologies[str(box_sig)].append(f"{aid}/{gname}")

        s_info = {}
        for sp in main_strips:
            sname = os.path.basename(sp)
            all_strip_variants.add(sname)
            shash = sha256_file(sp)[:16]
            with open(sp, "rb") as f:
                pl = plistlib.load(f)
            effects = pl["strips"][0]["effects"] if pl.get("strips") else []
            eff_list = []
            for e in effects:
                u = e.get("unit", {})
                ap = e.get("aupreset", {})
                tp = fourcc(u.get("type", 0))
                sub = fourcc(u.get("subtype", 0))
                mfr = fourcc(u.get("manufacturer", 0))
                unique_subtypes[(tp, sub, mfr)].add(e.get("displayname", ""))
                eff_list.append({
                    "name": e.get("displayname", ""),
                    "type": tp, "subtype": sub, "mfr": mfr,
                    "bypass": e.get("bypass", 0),
                    "extra_preset_keys": sorted(k for k in ap.keys() if k not in ("data", "type", "subtype", "manufacturer", "version", "name", "DefaultAudioChannelLayout", "classname")),
                })
            s_info[sname] = {
                "sha256_16": shash,
                "n_effects": len(eff_list),
                "effects": eff_list,
            }
            unique_strip_hashes[shash].append(f"{aid}/{sname}")

        p_info = {}
        for pp in propstrips:
            pname = os.path.basename(pp)
            with open(pp, "rb") as f:
                p_info[pname] = plistlib.load(f)

        # Check DSPDatabase.plist for any model/variant hints
        db_path = os.path.join(dsp_dir, "DSPDatabase.plist")
        db_speaker_entries = []
        if os.path.exists(db_path):
            with open(db_path, "rb") as f:
                db = plistlib.load(f)
            # Find speaker entries
            def walk_db(obj, path=""):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, str) and "builtin_speaker_out" in v:
                            db_speaker_entries.append((path + "/" + str(k), v))
                        else:
                            walk_db(v, path + "/" + str(k))
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        walk_db(v, f"{path}[{i}]")
            walk_db(db)

        # Check flow plist metadata (Acoustic ID, ChannelData count, ThieleSmall)
        fl_info = {}
        for fp in flow_plists:
            fname = os.path.basename(fp)
            with open(fp, "rb") as f:
                fl = plistlib.load(f)
            chd = fl.get("ChannelData", [])
            fl_info[fname] = {
                "sha256_12": sha256_file(fp)[:12],
                "keys": sorted(fl.keys()),
                "AcousticID": fl.get("Acoustic ID"),
                "n_ChannelData": len(chd) if isinstance(chd, list) else 0,
            }

        fleet[aid] = {
            "has_dsp": True,
            "graphs": g_info,
            "strips": s_info,
            "propstrips": p_info,
            "flow_plists": fl_info,
            "n_db_speaker_refs": len(db_speaker_entries),
        }

    # Print summary tables
    print("\n=== ALL UNIQUE AU SUBTYPES ACROSS ALL 41 AID* ===")
    for (tp, sub, mfr), names in sorted(unique_subtypes.items()):
        print(f"  {tp}/{sub}/{mfr}  ->  {sorted(names)}")

    print(f"\n=== ALL STRIP VARIANT FILENAMES ({len(all_strip_variants)}) ===")
    for v in sorted(all_strip_variants):
        print(f"  {v}")

    print(f"\n=== PER-AID OVERVIEW (41 AIDs) ===")
    print(f"{'AID':6s} {'ChIn':4s} {'ChOut':5s} {'GraphHash':12s} {'#Strips':7s} {'GeneralStripHash':16s} {'AU Box Subtypes (non-primitive)'}")
    print("-" * 115)
    for aid in sorted(fleet.keys(), key=lambda x: int(x[3:])):
        d = fleet[aid]
        if not d.get("has_dsp"):
            print(f"{aid:6s} (no DSP)")
            continue
        g0 = d["graphs"].get("builtin_speaker_out.dspg") or next(iter(d["graphs"].values()), {})
        s0 = d["strips"].get("builtin_speaker_out_general.austrip") or next(iter(d["strips"].values()), {})
        subs = [f"{e['name']}({e['subtype']})" for e in s0.get("effects", []) if e["mfr"] == "appl"]
        print(f"{aid:6s} {str(g0.get('numChansIn','-')):4s} {str(g0.get('numChansOut','-')):5s} {g0.get('sha256_12','-'):12s} {len(d['strips']):7d} {s0.get('sha256_16','-'):16s} {', '.join(subs)}")

    print(f"\n=== UNIQUE GENERAL/VARIANT STRIP HASH GROUPS ({len(unique_strip_hashes)} unique strips) ===")
    for sh, members in sorted(unique_strip_hashes.items(), key=lambda kv: kv[1][0]):
        if len(members) > 1:
            print(f"  DUPLICATE [{sh}]: {members}")

    print(f"\n=== UNIQUE GRAPH TOPOLOGIES ({len(unique_topologies)}) ===")
    for idx, (sig, members) in enumerate(sorted(unique_topologies.items(), key=lambda kv: -len(kv[1]))):
        print(f"  Topo {idx:2d} ({len(members):2d} AIDs): {members}")

    out = {
        "n_aids": len(aids),
        "unique_subtypes": {f"{tp}/{sub}/{mfr}": sorted(names) for (tp, sub, mfr), names in sorted(unique_subtypes.items())},
        "strip_variants": sorted(all_strip_variants),
        "unique_strip_hashes": dict(unique_strip_hashes),
        "n_unique_strips": len(unique_strip_hashes),
        "n_unique_topologies": len(unique_topologies),
        "fleet": fleet,
    }
    with open(os.path.join(RES, "fleet_survey.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/fleet_survey.json")


if __name__ == "__main__":
    main()
