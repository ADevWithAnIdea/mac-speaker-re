#!/usr/bin/env python3
"""Experiment C (Part 2): Exact Thermal Power Scale, 10ms Transition Inspection, Closed-Form Fit & Full-Chain 4kHz Test."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
FULL_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC2_closed_form_fit.json"
SR = 48000

PID_ENABLE_CL = 1
PID_SLOW_REL = 1048578
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_THARD, LO_TSOFT, LO_MAX_TEMP_ATT, LO_HEADROOM = 3, 4, 25, 26

DRIVERS = {
    "AID37_W": dict(aid="AID37", nch=4, ch=0, vfs=11.90, rdc=4.211228, rpar=0.246, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349,
                    rc=32.1, tc=4.70, rm=20.0, tm=66.5, tamb=50.0, slow_rel_s=100.0),
    "AID37_T": dict(aid="AID37", nch=4, ch=2, vfs=11.89, rdc=3.546,    rpar=0.268, bl=0.213,    mms=0.042e-3, rms=0.0966,   kms=8875.0,
                    rc=140.0, tc=1.47, rm=200.0, tm=52.0, tamb=50.0, slow_rel_s=100.0),
    "AID44_S": dict(aid="AID44", nch=2, ch=0, vfs=7.30,  rdc=4.200,    rpar=0.100, bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0,
                    rc=38.0, tc=3.30, rm=26.0, tm=100.0, tamb=50.0, slow_rel_s=20.0),
}


def ts_power_modes(drv, freq_hz):
    """Compare candidate electrical power models per V_rms^2."""
    s = 1j * 2.0 * math.pi * freq_hz
    zm = s * drv["mms"] + drv["rms"] + drv["kms"] / s
    z_mot = (drv["bl"] ** 2) / zm
    # Model 1: I = V / (R_dc + Z_mot), P = |I|^2 * R_dc (pure coil Joule power, no R_par)
    i1 = 1.0 / (drv["rdc"] + z_mot)
    p_coil_no_rpar = (abs(i1) ** 2) * drv["rdc"]
    # Model 2: I = V / (R_dc + R_par + Z_mot), P = |I|^2 * R_dc
    i2 = 1.0 / (drv["rdc"] + drv["rpar"] + z_mot)
    p_coil_with_rpar = (abs(i2) ** 2) * drv["rdc"]
    # Model 3: Real power Re(V * I^*) = Re(1 / (R_dc + Z_mot)) (includes mechanical damping power!)
    p_real_no_rpar = (1.0 / (drv["rdc"] + z_mot)).real
    # Model 4: Real power Re(1 / (R_dc + R_par + Z_mot))
    p_real_with_rpar = (1.0 / (drv["rdc"] + drv["rpar"] + z_mot)).real
    # Model 5: R_dc - R_par (coil resistance = R_dc - R_par! Wait: check if R_dc in bank15 includes R_par!)
    i5 = 1.0 / ((drv["rdc"] - drv["rpar"]) + z_mot)
    p_rdc_minus_rpar = (abs(i5) ** 2) * (drv["rdc"] - drv["rpar"])
    return {
        "coil_no_rpar": p_coil_no_rpar,
        "coil_with_rpar": p_coil_with_rpar,
        "real_no_rpar": p_real_no_rpar,
        "real_with_rpar": p_real_with_rpar,
        "rdc_minus_rpar": p_rdc_minus_rpar,
    }


def run_lsm_csv(aid, nch, x_in, lsm_params=None):
    with tempfile.TemporaryDirectory(prefix="expC2_") as td:
        in_p = os.path.join(td, "in.f32")
        csv_p = os.path.join(td, "log.csv")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-L", csv_p, "-q", "off", "-K", "1"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = []
        with open(csv_p) as f:
            hdr = f.readline().strip().split(",")
            for line in f:
                vals = line.strip().split(",")
                if len(vals) == len(hdr):
                    rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
        return rows


def main():
    res = {"power_model_onset_check": {}, "fine_transitions": {}, "closed_form_fit": {}, "full_10stage_tweeter": {}}

    # =========================================================================
    # 1. Exact Open-Loop Power Model Check via Onset Times (T_vc = 120.0 C)
    # =========================================================================
    print("=== 1. Exact Open-Loop Power Model Check at Thermal Onset (T_soft = 120.0 C) ===")
    c1 = json.load(open("/Users/user/gravity/audio_investigation/safety_deep/results/expC_thermal_law.json"))
    onset_cases = [
        ("AID37_W_m6dB",  "AID37_W", 1000.0,  -6.0),
        ("AID37_W_m3dB",  "AID37_W", 1000.0,  -3.0),
        ("AID37_W_0dB",   "AID37_W", 1000.0,   0.0),
        ("AID37_T_m18dB", "AID37_T", 4000.0, -18.0),
        ("AID37_T_m12dB", "AID37_T", 4000.0, -12.0),
        ("AID37_T_m6dB",  "AID37_T", 4000.0,  -6.0),
        ("AID44_S_m3dB",  "AID44_S", 1000.0,  -3.0),
        ("AID44_S_0dB",   "AID44_S", 1000.0,   0.0),
    ]
    for name, dk, f, adb in onset_cases:
        t_on = c1["C1_step_responses"][name]["onset_s"]
        d = DRIVERS[dk]
        vrms2 = ((10.0 ** (adb / 20.0)) * d["vfs"]) ** 2 / 2.0
        pms = ts_power_modes(d, f)
        foster_gain = d["rc"] * (1.0 - math.exp(-t_on / d["tc"])) + d["rm"] * (1.0 - math.exp(-t_on / d["tm"]))
        t_preds = {k: round(d["tamb"] + vrms2 * pv * foster_gain, 2) for k, pv in pms.items()}
        print(f"  {name:15s} (t_on={t_on:6.3f}s): " + "  ".join(f"{k}={v:.2f}C" for k, v in t_preds.items()))
        res["power_model_onset_check"][name] = {"onset_s": t_on, "T_at_onset_by_model": t_preds}

    # Check R_par dependence directly by perturbing ParasiticResistance (lo=1) on AID37_W!
    print("\n=== 1b. Direct ParasiticResistance (pid 1058817) Perturbation Check on AID37_W (-6 dBFS) ===")
    N = int(8.0 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, 4), dtype=np.float32)
    x[:, 0] = ((10.0 ** (-6.0 / 20.0)) * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    for rpar_test in [0.0, 0.246, 1.0, 2.0]:
        prm = {PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
               PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0, ch_pid(0, 1): rpar_test}
        rows = run_lsm_csv("AID37", 4, x, prm)
        ref_rms = (10.0 ** (-6.0 / 20.0)) / math.sqrt(2.0)
        t_on = next((r["time_s"] for r in rows if r["time_s"] > 0.1 and 20*math.log10(max(r["out_rms_0"],1e-12)/ref_rms) < -0.05), None)
        p_early = min(rows, key=lambda r: abs(r["time_s"] - 2.0))["lsm_model_pwr"]
        p_amp = min(rows, key=lambda r: abs(r["time_s"] - 2.0))["lsm_amp_in_pwr"]
        print(f"  R_par={rpar_test:.3f} ohm: onset={t_on} s  P_mod(2s)={p_early:.4f}W  P_amp(2s)={p_amp:.4f}W")
        res["power_model_onset_check"][f"rpar_perturb_{rpar_test}"] = {"onset_s": t_on, "p_mod": p_early, "p_amp": p_amp}

    # Also check onset with R_dc perturbation (pid 15361) AND check fine 10.67 ms trace around first/second jump!
    print("\n=== 2. Fine 10.67 ms Trace Around Onset (2.8..5.5s), Jump 2 (13.8..14.6s), and Cooldown (30..35s) ===")
    N2 = int(45.0 * SR)
    t2 = np.arange(N2, dtype=np.float64) / SR
    x2 = np.zeros((N2, 4), dtype=np.float32)
    amp_on = 10.0 ** (-6.0 / 20.0)
    amp_pr = 10.0 ** (-50.0 / 20.0)
    env = np.where(t2 < 30.0, amp_on, amp_pr)
    x2[:, 0] = (env * np.sin(2 * np.pi * 1000.0 * t2)).astype(np.float32)
    prm_base = {PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
                PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0}
    rows = run_lsm_csv("AID37", 4, x2, prm_base)
    ts = np.array([r["time_s"] for r in rows])
    out_rms = np.array([r["out_rms_0"] for r in rows])
    gdb = np.array([
        20.0 * math.log10(max(out_rms[i], 1e-12) / ((amp_on if ts[i] < 30.0 else amp_pr) / math.sqrt(2.0)))
        for i in range(len(ts))
    ])
    # Find exact step jumps in gdb (|dg| > 0.05 dB in one 10.67ms block)
    jumps = []
    for i in range(5, len(ts) - 1):
        if abs(ts[i] - 30.0) < 0.05:
            continue
        dg = gdb[i] - gdb[i - 1]
        if abs(dg) > 0.04:
            jumps.append((round(float(ts[i]), 4), round(float(gdb[i - 1]), 3), round(float(gdb[i]), 3), round(float(dg), 3)))
    print(f"  All 10.67ms steps with |dg|>0.04 dB (total {len(jumps)}):")
    for j in jumps[:30]:
        print(f"    t={j[0]:7.4f}s: {j[1]:+6.3f} -> {j[2]:+6.3f} dB (dg={j[3]:+6.3f} dB)")
    res["fine_transitions"]["jumps_gt_0p04dB"] = jumps[:40]

    # Inspect cooldown recovery rate dg/dt vs g and vs T_c during t=30.5..44.5s!
    print("\n  Cooldown recovery curve (t=30.5..44.5s, 1s steps):")
    for tq in range(31, 45):
        i = int(np.argmin(np.abs(ts - tq)))
        i_prev = int(np.argmin(np.abs(ts - (tq - 1.0))))
        g_lin = 10.0 ** (gdb[i] / 20.0)
        print(f"    t={ts[i]:5.2f}s: g={gdb[i]:+7.4f} dB (lin={g_lin:.5f})  dg/dt={gdb[i]-gdb[i_prev]:+.4f} dB/s  ratio_db={gdb[i]/gdb[i_prev]:.5f}")

    # =========================================================================
    # 3. Fit Closed-Form Thermal Control Law Across ALL C1 Traces & Sweeps!
    # =========================================================================
    print("\n=== 3. Fitting Closed-Form Thermal Control Law ===")
    # First inspect exact cooldown recovery across SlowRel = 1s, 5s, 20s, 100s
    for sname, tau_rel in [("SlowRel_1s", 1.0), ("SlowRel_5s", 5.0), ("SlowRel_20s", 20.0), ("SlowRel_100s", 100.0)]:
        sw = c1["C1_param_sweeps"][sname]
        tg = np.array(sw["t_grid"]); gg = np.array(sw["g_grid"]); tcg = np.array(sw["Tc_grid"])
        # Extract cooldown (t >= 31.0 and g < -0.2)
        mask = (tg >= 31.5) & (gg < -0.2)
        if np.sum(mask) >= 3:
            tcool = tg[mask]; gcool = gg[mask]
            # Fit exponential decay of |g_db| -> tau_db, AND linear-in-dB slope -> dB/s
            # Also check exponential decay of (1 - g_lin)
            ratios = np.diff(np.log(np.abs(gcool))) / np.diff(tcool)
            tau_db_est = -1.0 / np.mean(ratios)
            slope_dbs = np.mean(np.diff(gcool) / np.diff(tcool))
            print(f"  {sname:14s} (param={tau_rel:5.1f}s): est_tau_db={tau_db_est:6.2f}s  mean_slope={slope_dbs:+.4f} dB/s  (g at 31.5,35,40,44s: {np.interp([31.5,35,40,44], tg, gg).round(3)})")

    # =========================================================================
    # 4. Full 10-Stage macOS AID37 Chain (mvsc=1.0, -P default) on 0 dBFS 4 kHz Sine & Square (60s)
    # =========================================================================
    print("\n=== 4. Full 10-Stage macOS AID37 Chain (mvsc=1.0, -P default) Tweeter Burnout Check (60s) ===")
    N60 = 60 * SR
    t60 = np.arange(N60, dtype=np.float64) / SR
    for wname, sig in [
        ("sine_4kHz_0dBFS", 0.99 * np.sin(2 * np.pi * 4000.0 * t60)),
        ("square_4kHz_0dBFS", 0.99 * np.sign(np.sin(2 * np.pi * 4000.0 * t60))),
        ("sine_3500Hz_0dBFS", 0.99 * np.sin(2 * np.pi * 3500.0 * t60)),
    ]:
        x2s = np.column_stack([sig, sig]).astype(np.float32)
        with tempfile.TemporaryDirectory(prefix="expC_full_") as td:
            inp = os.path.join(td, "in.f32")
            outp = os.path.join(td, "out.f32")
            x2s.tofile(inp)
            r = subprocess.run([FULL_HOST, "-v", "1.0", "-P", "default", "-c", "2", inp, outp],
                               capture_output=True, text=True, check=True)
            y4 = np.fromfile(outp, dtype=np.float32).reshape(-1, 4)
            dt_c, dt_m, dt_ch, dt_mh = 0.0, 0.0, 0.0, 0.0
            a50 = 0.0037105 / (1.0 + 0.0037105 * 30.0)
            ac, am = math.exp(-1.0 / 1.47), math.exp(-1.0 / 52.0)
            s_info = {}
            max_tc_cold, max_tc_hot = 50.0, 50.0
            for s in range(60):
                seg = y4[s * SR:(s + 1) * SR, 2].astype(np.float64)
                rms = float(np.sqrt(np.mean(seg ** 2)))
                pk = float(np.max(np.abs(seg)))
                pw = ((rms * 11.89) ** 2) / 3.546
                dt_c = ac * dt_c + (1.0 - ac) * 140.0 * pw
                dt_m = am * dt_m + (1.0 - am) * 200.0 * pw
                Tc = 50.0 + dt_c + dt_m
                Th = 50.0 + dt_ch + dt_mh
                pwh = ((rms * 11.89) ** 2) / (3.546 * (1.0 + a50 * (Th - 50.0)))
                dt_ch = ac * dt_ch + (1.0 - ac) * 140.0 * pwh
                dt_mh = am * dt_mh + (1.0 - am) * 200.0 * pwh
                Tc_h = 50.0 + dt_ch + dt_mh
                max_tc_cold = max(max_tc_cold, Tc)
                max_tc_hot = max(max_tc_hot, Tc_h)
                if (s + 1) in (1, 2, 5, 10, 30, 60):
                    s_info[f"s{s+1}"] = {
                        "lt_rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
                        "lt_pk": round(pk, 4), "P_w": round(pw, 4),
                        "Tc_coldR": round(Tc, 1), "Tc_hotR": round(Tc_h, 1), "Tm_coldR": round(50.0 + dt_m, 1)
                    }
            print(f"  Full macOS {wname:20s}: s1={s_info['s1']['lt_rms_dbfs']:+.2f}dBFS ({s_info['s1']['P_w']:.3f}W) -> s60={s_info['s60']['lt_rms_dbfs']:+.2f}dBFS ({s_info['s60']['P_w']:.3f}W) | max Tc_coldR={max_tc_cold:.1f}C Tc_hotR={max_tc_hot:.1f}C")
            res["full_10stage_tweeter"][wname] = {"max_Tc_coldR": round(max_tc_cold, 1), "max_Tc_hotR": round(max_tc_hot, 1), "snapshots": s_info}

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
