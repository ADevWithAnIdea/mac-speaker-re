#!/usr/bin/env python3
"""Experiment D: Full 41-Mac Fleet Speaker Protection Audit (lsm2, spp3, atsp) + 6-Speaker Pro (AID35/AID42/AID36) Probe."""
import glob
import json
import math
import os
import plistlib
import re
import struct
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expD_fleet_and_6spkr.json"
TUNINGS_DIR = "/System/Library/Audio/Tunings"
SR = 48000


def get_strip_prot_info(aid):
    sp = os.path.join(TUNINGS_DIR, aid, "DSP", "Strips", "builtin_speaker_out_general.austrip")
    if not os.path.exists(sp):
        return None
    pl = plistlib.load(open(sp, "rb"))
    effs = pl.get("strips", [{}])[0].get("effects", [])
    prot = None
    has_sysid = False
    for e in effs:
        dn = e.get("displayname", "")
        u = e.get("unit", {})
        st = u.get("subtype", 0)
        st_s = struct.pack(">I", st).decode("ascii", "replace") if isinstance(st, int) else str(st)
        if st_s == "lsid" or dn == "SysID":
            has_sysid = True
        if dn in ("LSM", "SpeakerProtect", "SpeakerProtection") or st_s in ("lsm2", "spp3", "atsp"):
            prot = (dn, st_s, e)
    return prot, has_sysid, [e.get("displayname", "") for e in effs]


def get_flow_channels(aid):
    """Find speaker output channel count from flow/config plists in AIDxx."""
    # Check Graphs / flow plists
    for fp in glob.glob(os.path.join(TUNINGS_DIR, aid, "**", "*.plist"), recursive=True):
        try:
            pl = plistlib.load(open(fp, "rb"))
            if isinstance(pl, dict):
                # Check graph connections or boxes
                if "boxes" in pl or "Boxes" in pl:
                    boxes = pl.get("boxes") or pl.get("Boxes") or []
                    for b in boxes:
                        if isinstance(b, dict) and b.get("name", b.get("Name", "")) in ("LSM", "SpeakerProtect", "SpeakerProtection"):
                            for k in ("inputChannels", "outputChannels", "NumChannels", "numChannels"):
                                if k in b:
                                    return int(b[k])
        except Exception:
            pass
    # Also check GenericDSPDatabase or Config/<AID>
    cfg_p = os.path.join(TUNINGS_DIR, "Config", f"{aid}.plist")
    return None


def introspect_aid(aid, try_chs=(6, 4, 2, 1, 8)):
    with tempfile.TemporaryDirectory(prefix=f"expD_{aid}_") as td:
        jp = os.path.join(td, "prot.json")
        for c in try_chs:
            r = subprocess.run([HOST, "-a", aid, "-c", str(c), "-B", "-I", jp], capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(jp):
                return json.load(open(jp)), c, r.stdout.strip()
    return None, None, ""


def summarize_lsm2(aid, params):
    pm = {p["id"]: p["val"] for p in params}
    spkr_types = {}
    for p in params:
        m = re.match(r"Ch(\d+)SpeakerType$", p["name"])
        if m:
            spkr_types[int(m.group(1))] = int(round(p["val"]))
    # Check Ch*Tuning (pid 2052..2059) too
    ch_tunings = {c: int(round(pm.get(2052 + c, 0.0))) for c in range(8)}
    ch_details = []
    for c in range(8):
        base = (1034 + c) << 10
        if base not in pm: continue
        ch_details.append({
            "ch": c, "spkr_type": spkr_types.get(c, -1), "tuning": ch_tunings.get(c, -1),
            "vfs": round(pm.get(base + 0, 0.0), 3),
            "rpar": round(pm.get(base + 1, 0.0), 4),
            "xmax_mm": round(pm.get(base + 2, 0.0) * 1e3, 4),
            "thard": round(pm.get(base + 3, 0.0), 1),
            "tsoft": round(pm.get(base + 4, 0.0), 1),
            "vlim0": round(pm.get(base + 9, 0.0), 4),
            "vlim1": round(pm.get(base + 10, 0.0), 4),
            "vlim2": round(pm.get(base + 11, 0.0), 4),
            "bands": [round(pm.get(base + 17 + b, 0.0), 1) for b in range(5)],
            "max_vel_att": round(pm.get(base + 22, 0.0), 1),
            "ign_lo": int(round(pm.get(base + 23, 0.0))),
            "ign_hi": int(round(pm.get(base + 24, 0.0))),
            "max_temp_att": round(pm.get(base + 25, 0.0), 1),
            "headroom": round(pm.get(base + 26, 0.0), 2),
            "bw_enum": int(round(pm.get(base + 29, 0.0))),
            "sys_num": int(round(pm.get(base + 30, 0.0))),
        })
    th_banks = {}
    for b_idx, hi in enumerate([18, 19, 20]):
        base = hi << 10
        if base in pm:
            th_banks[f"type{b_idx}_hi{hi}"] = {
                "r_vc": round(pm.get(base + 3, 0.0), 3), "tau_vc": round(pm.get(base + 4, 0.0), 3),
                "r_mag": round(pm.get(base + 5, 0.0), 3), "tau_mag": round(pm.get(base + 6, 0.0), 3),
                "tamb": round(pm.get(base + 7, 0.0), 1), "alpha20": round(pm.get(base + 8, 0.0), 6),
                "n_par": int(round(pm.get(base + 16, 1.0))),
            }
    mech_banks = {}
    for b_idx, hi in enumerate([15, 16, 17]):
        base = hi << 10
        if base in pm:
            mms = pm.get(base + 5, 0.0) * 1e-3
            kms = pm.get(base + 7, 0.0)
            f0 = math.sqrt(kms / mms) / (2 * math.pi) if (mms > 0 and kms > 0) else 0.0
            mech_banks[f"type{b_idx}_hi{hi}"] = {
                "rdc": round(pm.get(base + 1, 0.0), 4), "bl": round(pm.get(base + 4, 0.0), 4),
                "mms_g": round(pm.get(base + 5, 0.0), 4), "rms": round(pm.get(base + 6, 0.0), 4),
                "kms": round(pm.get(base + 7, 0.0), 2), "f0_hz": round(f0, 1),
            }
    pbase = 1042 << 10
    return {
        "enable_cl": int(round(pm.get(1, 0.0))),
        "slow_rel_ms": round(pm.get(1048578, 0.0), 1),
        "ctrl_peak": int(round(pm.get(1048580, 0.0))),
        "ctrl_disp": int(round(pm.get(1048581, 0.0))),
        "ctrl_vel": int(round(pm.get(1048582, 0.0))),
        "ctrl_pwr": int(round(pm.get(1048583, 0.0))),
        "ctrl_temp": int(round(pm.get(1048584, 0.0))),
        "num_systems": int(round(pm.get(1048585, 0.0))),
        "link_slow": int(round(pm.get(1048586, 0.0))),
        "comp_res": int(round(pm.get(1048587, 0.0))),
        "use_fast_pk": int(round(pm.get(1048590, 0.0))),
        "unlink_temp": int(round(pm.get(1048595, 0.0))),
        "pwr_hard_w": [round(pm.get(pbase + 4 + k, 0.0), 4) for k in range(4)],
        "th_banks": th_banks,
        "mech_banks": mech_banks,
        "channels": ch_details,
    }


def summarize_generic(params):
    """Extract key thermal/mechanical/linking parameters from spp3 or atsp by parameter name."""
    out = {"n_params": len(params), "key_params": {}}
    # Group interesting named parameters
    for p in params:
        n = p["name"]
        if any(k in n for k in ("Temp", "Thermal", "Xmax", "Displace", "Vel", "Limit", "Link", "Channel", "Num", "Power", "Mode", "Enable", "Bypass", "Release", "Attack", "Pilot", "Rdc", "Re", "Bl", "Mms", "Kms", "Rms", "Gain", "Atten", "Scale", "Max")):
            if len(out["key_params"]) < 120:
                out["key_params"][f"{p['id']}:{n}"] = round(p["val"], 5)
    return out


def probe_6ch_lsm2_or_spp3(aid, subtype, nch):
    print(f"\n=== D2: Black-Box Probe of {aid} ({subtype}, {nch}ch) ===")
    with tempfile.TemporaryDirectory(prefix=f"expD_probe_{aid}_") as td:
        jp = os.path.join(td, "p.json")
        r = subprocess.run([HOST, "-a", aid, "-c", str(nch), "-B", "-Y", "-I", jp], capture_output=True, text=True)
        print(f"  Bus probe ({aid}):")
        for line in r.stdout.strip().splitlines()[:12]:
            print("   ", line)
        params = json.load(open(jp)) if os.path.exists(jp) else []
        res = {"aid": aid, "subtype": subtype, "nch": nch, "bus_probe": r.stdout.strip(), "n_params": len(params)}
        if subtype == "lsm2":
            summ = summarize_lsm2(aid, params)
            res["summary"] = summ
            for c in summ["channels"][:nch]:
                print(f"    ch{c['ch']}: spkrType={c['spkr_type']} sysNum={c['sys_num']} bw={c['bw_enum']} Vfs={c['vfs']}V Xmax={c['xmax_mm']}mm V0={c['vlim0']} MaxT={c['max_temp_att']}dB Bands={c['bands']}")
            # Thermal linking test (drive ch0 alone -> check all nch channels with LinkSlow=1 vs LinkSlow=0)
            N = int(12.0 * SR)
            t = np.arange(N, dtype=np.float64) / SR
            th_res = {}
            for tag, drv_ch, freq, amp, link_s in [
                ("drv_ch0_link1", 0, 1000.0, 0.50, 1),
                ("drv_ch0_link0", 0, 1000.0, 0.50, 0),
                ("drv_ch2_link0", 2, 4000.0, 0.25, 0),
                ("drv_ch4_link0", 4, 1000.0, 0.50, 0) if nch >= 6 else ("drv_ch3_link0", 3, 4000.0, 0.25, 0),
            ]:
                x = np.zeros((N, nch), dtype=np.float32)
                for c in range(nch):
                    x[:, c] = (0.015 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
                x[:, drv_ch] = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
                inp = os.path.join(td, "in.f32"); csvp = os.path.join(td, "log.csv")
                x.tofile(inp)
                cmd = [HOST, "-a", aid, "-c", str(nch), "-i", inp, "-L", csvp, "-q", "off", "-K", "4",
                       "-p", "1=0", "-p", "1048580=0", "-p", "1048581=0", "-p", "1048582=0",
                       "-p", "1048583=0", "-p", "1048584=1", "-p", "1048587=0", "-p", f"1048586={link_s}"]
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                rows = []
                with open(csvp) as f:
                    hdr = f.readline().strip().split(",")
                    for line in f:
                        vals = line.strip().split(",")
                        if len(vals) == len(hdr):
                            rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
                onset = next((rw["time_s"] for rw in rows if rw["time_s"] > 0.1 and rw[f"gain_db_{drv_ch}"] < -0.15), None)
                gs = [round(rows[-5][f"gain_db_{c}"], 2) for c in range(nch)]
                print(f"  Thermal {tag:15s}: onset={str(round(onset,2)) if onset else 'None':>6s}s  end_gains={gs}")
                th_res[tag] = {"onset_s": round(onset, 3) if onset else None, "end_gains_db": gs}
            res["thermal_tests"] = th_res

            # Mechanical (Velocity + Peak) per-channel test
            Nm = int(1.4 * SR)
            tm = np.arange(Nm, dtype=np.float64) / SR
            xm = np.zeros((Nm, nch), dtype=np.float32)
            for c in range(nch):
                xm[:, c] = (0.02 * np.sin(2 * np.pi * 521.0 * tm)).astype(np.float32)
            xm[:, 0] = (0.50 * np.sin(2 * np.pi * 521.0 * tm)).astype(np.float32)
            inp = os.path.join(td, "inm.f32"); outp = os.path.join(td, "outm.f32")
            xm.tofile(inp)
            cmd = [HOST, "-a", aid, "-c", str(nch), "-i", inp, "-o", outp, "-q", "off",
                   "-p", "1=0", "-p", "1048580=0", "-p", "1048581=0", "-p", "1048582=1",
                   "-p", "1048583=0", "-p", "1048584=0", "-p", "1048587=0"]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            ym = np.fromfile(outp, dtype=np.float32).reshape(-1, nch)
            n0, lat, W = int(0.6 * SR), 352, int(0.5 * SR)
            vg = [round(20 * math.log10(max(float(np.sqrt(np.mean(ym[n0+lat:n0+lat+W, c]**2))), 1e-12) /
                                        max(float(np.sqrt(np.mean(xm[n0:n0+W, c]**2))), 1e-12)), 3) for c in range(nch)]
            print(f"  Vel ch0 521Hz: gains={vg}")
            res["vel_ch0_521Hz_gains_db"] = vg
        else:
            # spp3 or atsp: dump first 40 parameter names + run a 10s thermal/limiting probe!
            res["sample_params"] = [{"id": p["id"], "name": p["name"], "val": round(p["val"], 5)} for p in params[:60]]
            print(f"  {aid} ({subtype}) total params={len(params)}; first 15:")
            for p in params[:15]:
                print(f"    {p['id']:8d}  {p['name']:45s} = {p['val']:.5g}")
            # Run a 15s 0 dBFS 500 Hz + 1000 Hz thermal/excursion probe on ch0!
            N = int(15.0 * SR)
            t = np.arange(N, dtype=np.float64) / SR
            for f_probe, amp_probe, lbl in [(100.0, 0.90, "100Hz_0p9"), (500.0, 0.70, "500Hz_0p7"), (1000.0, 0.70, "1kHz_0p7")]:
                x = np.zeros((N, nch), dtype=np.float32)
                for c in range(nch):
                    x[:, c] = (0.02 * np.sin(2 * np.pi * f_probe * t)).astype(np.float32)
                x[:, 0] = (amp_probe * np.sin(2 * np.pi * f_probe * t)).astype(np.float32)
                inp = os.path.join(td, "in.f32"); csvp = os.path.join(td, "log.csv")
                x.tofile(inp)
                r2 = subprocess.run([HOST, "-a", aid, "-c", str(nch), "-i", inp, "-L", csvp, "-K", "8"], capture_output=True, text=True)
                if r2.returncode == 0 and os.path.exists(csvp):
                    rows = []
                    with open(csvp) as f:
                        hdr = f.readline().strip().split(",")
                        for line in f:
                            vals = line.strip().split(",")
                            if len(vals) == len(hdr):
                                rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
                    if rows:
                        g_early = [round(rows[min(5, len(rows)-1)][f"gain_db_{c}"], 2) for c in range(nch)]
                        g_end = [round(rows[-3][f"gain_db_{c}"], 2) for c in range(nch)]
                        print(f"  {aid} ({subtype}) {lbl:10s}: g_early={g_early} -> g_15s={g_end}")
                        res[f"probe_{lbl}"] = {"g_early": g_early, "g_15s": g_end}
                else:
                    print(f"  {aid} ({subtype}) {lbl}: render rc={r2.returncode} err={r2.stderr.strip()[:120]}")
                    res[f"probe_{lbl}_err"] = r2.stderr.strip()[:200]
        return res


def main():
    aids = sorted(
        [os.path.basename(p) for p in glob.glob(os.path.join(TUNINGS_DIR, "AID*")) if os.path.isdir(p)],
        key=lambda s: int(re.sub(r"\D", "", s))
    )
    print(f"=== D1: Full Fleet Audit Across All {len(aids)} AID* Models ===")

    # Check Mac model mapping in /System/Library/Audio/Tunings/Config or GenericDSPDatabase.plist
    aid_to_hw = {}
    gdsp = os.path.join(TUNINGS_DIR, "GenericDSPDatabase.plist")
    if os.path.exists(gdsp):
        try:
            pl = plistlib.load(open(gdsp, "rb"))
            # Walk to find any AID references
            def walk(o, path=""):
                if isinstance(o, dict):
                    for k, v in o.items():
                        walk(v, f"{path}/{k}")
                elif isinstance(o, list):
                    for i, v in enumerate(o):
                        walk(v, f"{path}[{i}]")
                elif isinstance(o, str) and "AID" in o:
                    m = re.search(r"AID(\d+)", o)
                    if m:
                        aid_to_hw.setdefault(f"AID{m.group(1)}", []).append(path)
            walk(pl)
        except Exception:
            pass

    fleet = []
    by_subtype = {"lsm2": [], "spp3": [], "atsp": []}
    for aid in aids:
        info = get_strip_prot_info(aid)
        if not info or not info[0]:
            continue
        (dn, st, eff), has_sysid, effs = info
        # Also read propstrip / flow for channel hints
        params, init_ch, bus_out = introspect_aid(aid, (6, 4, 2, 1))
        entry = {
            "aid": aid, "displayname": dn, "subtype": st, "has_sysid": has_sysid,
            "init_ch_ok": init_ch, "n_params": len(params) if params else 0,
        }
        # Extract latency from bus_out
        m_lat = re.search(r"latency=([0-9.]+)s \(([0-9.]+) samp\)", bus_out)
        if m_lat:
            entry["latency_ms"] = round(float(m_lat.group(1)) * 1e3, 3)
            entry["latency_samp"] = round(float(m_lat.group(2)), 1)
        if st == "lsm2" and params:
            entry["lsm2"] = summarize_lsm2(aid, params)
            # Determine active channels via Ch*Tuning / VoltsFullScale / SystemNumber
            ch_list = entry["lsm2"]["channels"]
            active = [c for c in ch_list if not (abs(c["vfs"]-9.0)<1e-3 and abs(c["thard"]-140)<0.1 and c["bands"]==[150.0,450.0,750.0,1200.0,1950.0])]
            entry["active_ch_inferred"] = len(active)
        elif params:
            entry["generic"] = summarize_generic(params)
        fleet.append(entry)
        by_subtype.setdefault(st, []).append(aid)
        print(f"  {aid:6s} | {st:4s} ({dn:17s}) | SysID={int(has_sysid)} | params={entry['n_params']:4d} | lat={str(entry.get('latency_ms','-')):>6s}ms ({str(entry.get('latency_samp','-')):>5s} smp)")

    print("\n=== Fleet Generation Breakdown ===")
    for st, lst in by_subtype.items():
        print(f"  {st:4s}: {len(lst):2d} models -> {lst}")

    # Deep black-box probe of AID42 (lsm2), AID35 (spp3, 6-speaker MacBook Pro!), AID36 (atsp)
    probes = {}
    probes["AID42_lsm2_6ch"] = probe_6ch_lsm2_or_spp3("AID42", "lsm2", 6)
    probes["AID35_spp3_6ch"] = probe_6ch_lsm2_or_spp3("AID35", "spp3", 6)
    probes["AID36_atsp_2ch"] = probe_6ch_lsm2_or_spp3("AID36", "atsp", 2)

    out = {
        "total_aids": len(aids),
        "by_subtype": by_subtype,
        "fleet": fleet,
        "deep_probes": probes,
    }
    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
