#!/usr/bin/env python3
"""Experiment D (Part 2): Complete 41-Mac Fleet Metadata (spp3/atsp/lsm2) + AID35 6-ch Tweeter/Woofer Linking + AID42 check."""
import glob
import json
import os
import plistlib
import re
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
TUNINGS_DIR = "/System/Library/Audio/Tunings"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expD2_fleet_details.json"
SR = 48000


def parse_propstrip_models(aid):
    """Read propstrip & referenced tuning plists for an AID (pure Apple tuning plist inspection)."""
    pstrip = os.path.join(TUNINGS_DIR, aid, "DSP", "Strips", "builtin_speaker_out_general.propstrip")
    info = {"propstrip_exists": os.path.exists(pstrip), "prot_props": {}}
    if not os.path.exists(pstrip):
        return info
    try:
        pl = plistlib.load(open(pstrip, "rb"))
        for b in pl.get("Boxes", []):
            name = b.get("Name", "")
            if name in ("LSM", "SpeakerProtect", "SpeakerProtection"):
                info["box_name"] = name
                for pr in b.get("Properties", []):
                    pnum = pr.get("Number")
                    if "Path" in pr:
                        p = pr["Path"]
                        info["prot_props"][str(pnum)] = {"path": p, "exists": os.path.exists(p)}
                        if os.path.exists(p) and p.endswith(".plist"):
                            try:
                                d = plistlib.load(open(p, "rb"))
                                if isinstance(d, dict):
                                    info["prot_props"][str(pnum)]["keys"] = list(d.keys())[:20]
                                    # Extract concise summary if spp3 / atsp speaker parameters are present
                                    for k in ("NumChannels", "Channels", "Speakers", "ChannelMap", "SpeakerModels", "ThermalModels", "LinkGroups"):
                                        if k in d:
                                            v = d[k]
                                            info["prot_props"][str(pnum)][k] = len(v) if isinstance(v, (list, dict)) else v
                            except Exception:
                                pass
                    elif "UInt32" in pr:
                        info["prot_props"][str(pnum)] = {"uint32": pr["UInt32"]}
    except Exception as e:
        info["err"] = str(e)
    return info


def get_flow_info(aid):
    """Find flow plist(s) and extract speaker output channel count & box names."""
    dsp_dir = os.path.join(TUNINGS_DIR, aid, "DSP")
    flows = glob.glob(os.path.join(dsp_dir, "**", "*flow*.plist"), recursive=True)
    res = {"flow_files": [os.path.relpath(f, dsp_dir) for f in flows]}
    for fp in flows:
        if "speaker_out" in fp or "aufx-flow" in fp or len(flows) == 1:
            try:
                pl = plistlib.load(open(fp, "rb"))
                # Look for output channel count
                txt = json.dumps(pl, default=str)
                m = re.findall(r'"(?:output|input)_channels":\s*(\d+)', txt, re.I)
                if m:
                    res["ch_hints"] = [int(x) for x in m]
                # Check wires / connections to output
                if "connections" in pl:
                    res["n_connections"] = len(pl["connections"])
                if "wires" in pl:
                    max_ch = 0
                    for w in pl["wires"]:
                        if isinstance(w, dict):
                            for k in ("dest", "src", "source", "destination"):
                                v = str(w.get(k, ""))
                                if "SpeakerProtect" in v or "LSM" in v or "Output" in v:
                                    mc = re.search(r"ch(\d+)|bus\d+:(\d+)", v)
                    res["n_wires"] = len(pl["wires"])
            except Exception:
                pass
    return res


def main():
    d1 = json.load(open("/Users/user/gravity/audio_investigation/safety_deep/results/expD_fleet_and_6spkr.json"))
    res = {"aid37_vs_aid42_vs_aid44": {}, "aid35_6ch_full_probe": {}, "spp3_fleet_params": {}, "propstrips": {}}

    # 1. Exact comparison of the 3 lsm2 models: AID37, AID42, AID44
    print("=== 1. Complete Comparison of All 3 `lsm2` Models (AID37, AID42, AID44) ===")
    for f in d1["fleet"]:
        if f["subtype"] == "lsm2":
            aid = f["aid"]
            l2 = f["lsm2"]
            # Check flow files for exact channel count
            fi = get_flow_info(aid)
            ps = parse_propstrip_models(aid)
            res["aid37_vs_aid42_vs_aid44"][aid] = {"lsm2": l2, "flow": fi, "propstrip": ps}
            print(f"\n  --- {aid} (flow={fi['flow_files']}) ---")
            print(f"    Flags: CL={l2['enable_cl']} Pk={l2['ctrl_peak']} Dsp={l2['ctrl_disp']} Vel={l2['ctrl_vel']} Pwr={l2['ctrl_pwr']} Tmp={l2['ctrl_temp']} LinkS={l2['link_slow']} UnlinkT={l2['unlink_temp']} NumSys={l2['num_systems']} SlowRel={l2['slow_rel_ms']}ms")
            print(f"    Thermal banks: {l2['th_banks']}")
            print(f"    Mech banks:    {l2['mech_banks']}")
            for c in l2["channels"]:
                print(f"    ch{c['ch']}: type={c['spkr_type']} tun={c['tuning']} sys={c['sys_num']} bw={c['bw_enum']} Vfs={c['vfs']} Xmax={c['xmax_mm']} Vlim=({c['vlim0']},{c['vlim1']},{c['vlim2']}) MaxT={c['max_temp_att']} T=({c['tsoft']}/{c['thard']}+{c['headroom']}) Bands={c['bands']}")

    # 2. Check AID42 with -c 4 vs -c 6 (why did AID42 have onset=0.13s?)
    print("\n=== 2. AID42 4-ch vs 6-ch Check & Why ch0 onset was 0.13s ===")
    with tempfile.TemporaryDirectory() as td:
        for nch_try in [4, 6]:
            N = int(12.0 * SR)
            t = np.arange(N, dtype=np.float64) / SR
            x = np.zeros((N, nch_try), dtype=np.float32)
            for c in range(nch_try):
                x[:, c] = (0.015 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
            x[:, 0] = (0.50 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
            inp = os.path.join(td, "in.f32"); csvp = os.path.join(td, "log.csv")
            x.tofile(inp)
            subprocess.run([HOST, "-a", "AID42", "-c", str(nch_try), "-i", inp, "-L", csvp, "-q", "off", "-K", "4",
                            "-p", "1=0", "-p", "1048580=0", "-p", "1048581=0", "-p", "1048582=0",
                            "-p", "1048583=0", "-p", "1048584=1", "-p", "1048587=0"], check=True, capture_output=True)
            rows = []
            with open(csvp) as f:
                hdr = f.readline().strip().split(",")
                for line in f:
                    vals = line.strip().split(",")
                    if len(vals) == len(hdr):
                        rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
            onset = next((r["time_s"] for r in rows if r["time_s"] > 0.1 and r["gain_db_0"] < -0.15), None)
            gs = [round(rows[-5][f"gain_db_{c}"], 2) for c in range(nch_try)]
            print(f"  AID42 -c {nch_try}: onset={onset}s  end_gains={gs}")
            res["aid37_vs_aid42_vs_aid44"][f"AID42_test_c{nch_try}"] = {"onset_s": onset, "end_gains": gs}

    # 3. AID35 (spp3, 6-speaker MacBook Pro): probe ALL 6 channels individually + tweeter thermal & displacement!
    print("\n=== 3. AID35 (spp3, 6-Speaker MacBook Pro) Full Per-Channel & Tweeter Probe ===")
    p35 = parse_propstrip_models("AID35")
    print(f"  AID35 propstrip: {p35}")
    # Also inspect the actual plist referenced by AID35 propstrip if any
    for k, v in p35.get("prot_props", {}).items():
        if isinstance(v, dict) and v.get("exists") and str(v.get("path", "")).endswith(".plist"):
            pl = plistlib.load(open(v["path"], "rb"))
            print(f"  AID35 prop {k} ({os.path.basename(v['path'])}): keys={list(pl.keys())[:15]}")
            res["aid35_6ch_full_probe"][f"prop_{k}_summary"] = {kk: (vv if not isinstance(vv, (bytes, list, dict)) else f"<{type(vv).__name__} len={len(vv)}>") for kk, vv in list(pl.items())[:25]}

    with tempfile.TemporaryDirectory() as td:
        # Dump all 20 params of AID35
        jp = os.path.join(td, "p35.json")
        subprocess.run([HOST, "-a", "AID35", "-c", "6", "-I", jp], check=True, capture_output=True)
        res["aid35_6ch_full_probe"]["all_20_params"] = json.load(open(jp))
        print("  AID35 all 20 params:")
        for p in res["aid35_6ch_full_probe"]["all_20_params"]:
            print(f"    {p['id']:4d}  {p['name']:42s} = {p['val']:.6g}")

        # Drive ch0, ch1, ch2, ch3, ch4, ch5 individually (15s) to map exact link groups on 6-spkr Pro!
        N = int(15.0 * SR)
        t = np.arange(N, dtype=np.float64) / SR
        link_map = {}
        for drv_ch, freq, amp in [(0, 500.0, 0.70), (2, 500.0, 0.70), (4, 4000.0, 0.50), (5, 4000.0, 0.50)]:
            x = np.zeros((N, 6), dtype=np.float32)
            for c in range(6):
                x[:, c] = (0.02 * np.sin(2 * np.pi * (500.0 if c < 4 else 4000.0) * t)).astype(np.float32)
            x[:, drv_ch] = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            inp = os.path.join(td, "in.f32"); csvp = os.path.join(td, "log.csv")
            x.tofile(inp)
            subprocess.run([HOST, "-a", "AID35", "-c", "6", "-i", inp, "-L", csvp, "-K", "8"], check=True, capture_output=True)
            rows = []
            with open(csvp) as f:
                hdr = f.readline().strip().split(",")
                for line in f:
                    vals = line.strip().split(",")
                    if len(vals) == len(hdr):
                        rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
            g_early = [round(rows[min(4, len(rows)-1)][f"gain_db_{c}"], 2) for c in range(6)]
            g_end = [round(rows[-3][f"gain_db_{c}"], 2) for c in range(6)]
            print(f"  AID35 drive ch{drv_ch} ({freq:.0f}Hz @{amp}): early={g_early} -> 15s={g_end}")
            link_map[f"drive_ch{drv_ch}_{int(freq)}Hz"] = {"g_early": g_early, "g_15s": g_end}
        res["aid35_6ch_full_probe"]["link_map"] = link_map

    # 4. Summarize ALL 19 spp3 models' key parameters & ALL 19 atsp models' propstrip info
    print("\n=== 4. All 19 `spp3` Models Summary ===")
    for f in d1["fleet"]:
        aid = f["aid"]
        res["propstrips"][aid] = parse_propstrip_models(aid)
        if f["subtype"] == "spp3":
            kp = f.get("generic", {}).get("key_params", {})
            # Extract clean fields
            row = {
                "amb_c": kp.get("4:ambient temperature"),
                "safe_tlim": kp.get("5:SafeTlim"),
                "th_att_s": kp.get("2:thermal/power control gain attack time"),
                "th_rel_s": kp.get("3:thermal/power control gain release time"),
                "la_ms": kp.get("8:LookaheadDelay_ms"),
                "th_en": kp.get("0:thermal protection enabled"),
                "cpms_en": kp.get("18:CPMS power control enabled"),
            }
            res["spp3_fleet_params"][aid] = row
            print(f"  {aid:6s}: Tamb={row['amb_c']} SafeTlim={row['safe_tlim']} thAtt={row['th_att_s']}s thRel={row['th_rel_s']}s LA={row['la_ms']}ms thEn={row['th_en']} cpms={row['cpms_en']}")

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
