#!/usr/bin/env python3
"""
Full-fleet black-box benchmark of universal_engine.py (100% parameter-driven,
zero pre-extracted IRs) against universal_host (Apple AUs) across ALL 27 unique
Mac speaker strips (covering 100% of all 41 AID* tunings in /System/Library/Audio/Tunings/).
"""
import json
import os
import struct
import subprocess
import time
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/universal_analysis"
HOST = os.path.join(BASE, "universal_host")
PLANS = os.path.join(BASE, "plans")
CAP = os.path.join(BASE, "captures")
RES = os.path.join(BASE, "results")
STIM_DIR = "/Users/user/gravity/audio_investigation/stage_analysis/stimuli"
SR = 48000

import sys
sys.path.insert(0, BASE)
from universal_engine import run_universal_graph

THIRD_OCT_CENTERS = [
    50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000
]


def read_wav_f32(path):
    with open(path, "rb") as f:
        raw = f.read()
    pos = 12; n_ch = 2
    while pos + 8 <= len(raw):
        cid = raw[pos:pos+4]
        csz = struct.unpack("<I", raw[pos+4:pos+8])[0]
        body = raw[pos+8:pos+8+csz]
        if cid == b"fmt ":
            _, n_ch, _, _, _, _ = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            return np.frombuffer(body, dtype=np.float32).reshape(-1, n_ch).copy()
        pos += 8 + csz + (csz & 1)
    raise ValueError(path)


def eval_pair(pred, ref, trim=5120):
    p = np.asarray(pred, dtype=np.float64)[trim:]
    r = np.asarray(ref, dtype=np.float64)[trim:]
    num = np.linalg.norm(p - r)
    den = np.linalg.norm(r) + 1e-15
    snr_db = float(-20.0 * np.log10((num + 1e-15) / den))

    N = len(r)
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    P = np.abs(np.fft.rfft(p, axis=0)) ** 2
    R = np.abs(np.fft.rfft(r, axis=0)) ** 2
    tot_R = np.sum(R, axis=0) + 1e-24
    errs = []
    for fc in THIRD_OCT_CENTERS:
        m = (freqs >= fc * 2**(-1/6)) & (freqs < fc * 2**(1/6))
        if not np.any(m):
            continue
        ep = np.sum(P[m], axis=0)
        er = np.sum(R[m], axis=0)
        for c in range(r.shape[1]):
            if er[c] > tot_R[c] * 1e-4:
                errs.append(abs(10.0 * np.log10((ep[c] + 1e-24) / (er[c] + 1e-24))))
    return {
        "snr_dB": round(snr_db, 2),
        "oct3_mean_dB": round(float(np.mean(errs)) if errs else 0.0, 4),
        "oct3_max_dB": round(float(np.max(errs)) if errs else 0.0, 4),
    }


def eval_impulse(pred, ref):
    # Peak latency match per channel + 1/3-oct mag error on full IR
    lat_p = [int(np.argmax(np.abs(pred[:, c]))) - 4800 for c in range(ref.shape[1])]
    lat_r = [int(np.argmax(np.abs(ref[:, c]))) - 4800 for c in range(ref.shape[1])]
    m = eval_pair(pred, ref, trim=4096)
    m["lat_pred"] = lat_p
    m["lat_ref"] = lat_r
    return m


def main():
    t0 = time.time()
    with open(os.path.join(RES, "fleet_enums.json")) as f:
        fe = json.load(f)

    x_imp = read_wav_f32(os.path.join(STIM_DIR, "impulse_LR_m40.wav"))
    x_sp = read_wav_f32(os.path.join(STIM_DIR, "speech.wav"))
    x_mu = read_wav_f32(os.path.join(STIM_DIR, "music_synth.wav"))

    cmd_log = []
    fleet_res = {}

    print(f"Benchmarking ALL {len(fe['reps'])} unique Mac speaker tunings (41/41 AIDs)...")
    print(f"{'Model/Strip':18s} {'Ch':3s} | {'Imp 1/3m':>8s} | {'Sp50 m':>7s} {'Sp100 m':>7s} | {'Mu50 m':>7s} {'Mu100 m':>7s} | {'Mean4':>7s} {'Worst4':>7s} | {'Covers'}")
    print("-" * 115)

    for rep in fe["reps"]:
        aid = rep["aid"]
        sname = rep["strip"]
        vtag = sname.replace("builtin_speaker_out_", "").replace(".austrip", "")
        key = f"{aid}_{vtag}"
        plan_p = os.path.join(PLANS, f"{key}.json")
        with open(plan_p) as f:
            plan = json.load(f)

        n_out = plan["num_out"]
        # Determine protection-off flags for spp3 (param 0=0, 1=0)
        extra_flags = []
        for s in plan["steps"]:
            if s["kind"] == "au" and s["au_sub"] == "spp3":
                extra_flags += ["-p", f"{s['name']}:0=0", "-p", f"{s['name']}:1=0"]

        # Run Apple host + universal_engine for: imp_v100, sp_v050, sp_v100, mu_v050, mu_v100
        runs = [
            ("imp_v100", os.path.join(STIM_DIR, "impulse_LR_m40.wav"), x_imp, 1.0, 0.0, True),
            ("sp_v050",  os.path.join(STIM_DIR, "speech.wav"),         x_sp,  0.5, -15.2184, False),
            ("sp_v100",  os.path.join(STIM_DIR, "speech.wav"),         x_sp,  1.0, 0.0,      False),
            ("mu_v050",  os.path.join(STIM_DIR, "music_synth.wav"),    x_mu,  0.5, -15.2184, False),
            ("mu_v100",  os.path.join(STIM_DIR, "music_synth.wav"),    x_mu,  1.0, 0.0,      False),
        ]
        m_dict = {}
        cdir = os.path.join(CAP, key)
        os.makedirs(cdir, exist_ok=True)
        for rname, wpath, xarr, mvsc, mvol, is_imp in runs:
            ref_f = os.path.join(cdir, f"{rname}_ref.f32")
            cmd = [HOST, "-j", plan_p, "-v", f"{mvsc:.4g}", "-g", f"{mvol:.4f}", "-P", "off", "-q", "off"] + extra_flags + [wpath, ref_f]
            cmd_log.append(" ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"Host failed on {key}/{rname}: {r.stderr}")
            y_ref = np.fromfile(ref_f, dtype=np.float32).reshape(-1, n_out)
            y_pred, _ = run_universal_graph(plan, xarr, mvsc=mvsc, mvol_db=mvol)
            m_dict[rname] = eval_impulse(y_pred, y_ref) if is_imp else eval_pair(y_pred, y_ref)

        m4 = np.mean([m_dict[k]["oct3_mean_dB"] for k in ("sp_v050", "sp_v100", "mu_v050", "mu_v100")])
        w4 = np.max([m_dict[k]["oct3_max_dB"] for k in ("sp_v050", "sp_v100", "mu_v050", "mu_v100")])
        covers = sorted(set(x.split("/")[0] for x in rep["all_members"]), key=lambda s: int(s[3:]))
        fleet_res[key] = {
            "aid": aid,
            "strip": sname,
            "num_out": n_out,
            "covers_aids": covers,
            "metrics": m_dict,
            "realistic_mean_oct3_dB": round(float(m4), 4),
            "realistic_worst_oct3_dB": round(float(w4), 4),
        }
        print(f"{key:18s} {n_out:2d}ch | {m_dict['imp_v100']['oct3_mean_dB']:8.4f} | {m_dict['sp_v050']['oct3_mean_dB']:7.3f} {m_dict['sp_v100']['oct3_mean_dB']:7.3f} | {m_dict['mu_v050']['oct3_mean_dB']:7.3f} {m_dict['mu_v100']['oct3_mean_dB']:7.3f} | {m4:7.3f} {w4:7.3f} | {','.join(covers)}")

    all_m4 = [v["realistic_mean_oct3_dB"] for v in fleet_res.values()]
    all_imp = [v["metrics"]["imp_v100"]["oct3_mean_dB"] for v in fleet_res.values()]
    n_under1 = sum(1 for x in all_m4 if x < 1.0)
    print("-" * 115)
    print(f"FLEET SUMMARY ({len(fleet_res)} unique strips / 41 AIDs): Impulse mean={np.mean(all_imp):.4f} dB (median={np.median(all_imp):.4f}) | Realistic mean={np.mean(all_m4):.4f} dB (median={np.median(all_m4):.4f}, <1.0 dB: {n_under1}/{len(fleet_res)}) in {time.time()-t0:.1f}s")

    with open(os.path.join(BASE, "fleet_benchmark_commands.log"), "w") as f:
        f.write("\n".join(cmd_log) + "\n")
    with open(os.path.join(RES, "fleet_benchmark.json"), "w") as f:
        json.dump(fleet_res, f, indent=2)
    print("Saved results/fleet_benchmark.json")


if __name__ == "__main__":
    main()
