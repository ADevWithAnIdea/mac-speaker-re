#!/usr/bin/env python3
"""Experiment C: Exact Thermal Control Law (10ms step responses + closed-form fit) & MaxTempAtten=12dB Saturation."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
FULL_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC_thermal_law.json"
SR = 48000

PID_ENABLE_CL = 1
PID_SLOW_REL = 1048578
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587
PID_TEMP_RATE = 1048603

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_THARD = 3
LO_TSOFT = 4
LO_MAX_TEMP_ATT = 25
LO_HEADROOM = 26

# Exact Foster + TS constants from LSM presets
DRIVERS = {
    "AID37_W": dict(aid="AID37", nch=4, ch=0, vfs=11.90, rdc=4.211228, rpar=0.246, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349,
                    rc=32.1, tc=4.70, rm=20.0, tm=66.5, tamb=50.0, slow_rel_s=100.0),
    "AID37_T": dict(aid="AID37", nch=4, ch=2, vfs=11.89, rdc=3.546,    rpar=0.268, bl=0.213,    mms=0.042e-3, rms=0.0966,   kms=8875.0,
                    rc=140.0, tc=1.47, rm=200.0, tm=52.0, tamb=50.0, slow_rel_s=100.0),
    "AID44_S": dict(aid="AID44", nch=2, ch=0, vfs=7.30,  rdc=4.200,    rpar=0.100, bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0,
                    rc=38.0, tc=3.30, rm=26.0, tm=100.0, tamb=50.0, slow_rel_s=20.0),
}


def ts_coil_power_per_vrms2(drv, freq_hz, include_rpar=False):
    """Exact real electrical power dissipated in voice coil R_dc per V_rms^2: |I|^2 * R_dc."""
    s = 1j * 2.0 * math.pi * freq_hz
    zm = s * drv["mms"] + drv["rms"] + drv["kms"] / s
    r_tot = drv["rdc"] + (drv["rpar"] if include_rpar else 0.0)
    z_elec = r_tot + (drv["bl"] ** 2) / zm
    i_per_v = 1.0 / z_elec
    return (abs(i_per_v) ** 2) * drv["rdc"]


def run_lsm_csv(aid, nch, x_in, lsm_params=None, log_stride=1):
    with tempfile.TemporaryDirectory(prefix="expC_") as td:
        in_p = os.path.join(td, "in.f32")
        csv_p = os.path.join(td, "log.csv")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-L", csv_p, "-q", "off", "-K", str(log_stride)]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = []
        with open(csv_p) as f:
            hdr = f.readline().strip().split(",")
            for line in f:
                vals = line.strip().split(",")
                if len(vals) != len(hdr):
                    continue
                rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
        return rows


def base_temp_only(extra=None):
    p = {
        PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
        PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0,
    }
    if extra:
        p.update(extra)
    return p


def run_step_cooldown(drv_key, freq_hz, amp_db, on_s=30.0, off_s=15.0, extra_params=None):
    d = DRIVERS[drv_key]
    N_on = int(on_s * SR)
    N_off = int(off_s * SR)
    N = N_on + N_off
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, d["nch"]), dtype=np.float32)
    amp_on = 10.0 ** (amp_db / 20.0)
    amp_probe = 10.0 ** (-50.0 / 20.0)  # tiny probe tone during cooldown to read exact g_th(t)
    env = np.empty(N, dtype=np.float64)
    env[:N_on] = amp_on
    env[N_on:] = amp_probe
    x[:, d["ch"]] = (env * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)

    rows = run_lsm_csv(d["aid"], d["nch"], x, base_temp_only(extra_params), log_stride=1)
    ch = d["ch"]
    # Extract aligned time series (note: LSM has 352-sample = 7.33ms latency; skip first 2 blocks and 2 blocks around step)
    ts = np.array([r["time_s"] for r in rows])
    in_rms = np.array([r[f"in_rms_{ch}"] for r in rows])
    out_rms = np.array([r[f"out_rms_{ch}"] for r in rows])
    mpwr = np.array([r["lsm_model_pwr"] for r in rows])
    hlth = np.array([r["lsm_health"] for r in rows])
    # Gain in dB (clean away the 1-block latency edge at t=0 and t=on_s)
    gdb = np.zeros_like(ts)
    for i in range(len(ts)):
        if ts[i] < 0.03 or abs(ts[i] - on_s) < 0.03:
            gdb[i] = gdb[i - 1] if i > 0 else 0.0
        else:
            ref_rms = (amp_on if ts[i] < on_s else amp_probe) / math.sqrt(2.0)
            gdb[i] = 20.0 * math.log10(max(out_rms[i], 1e-12) / ref_rms)
    return ts, gdb, out_rms, mpwr, hlth


def integrate_foster_from_output(drv_key, freq_hz, ts, out_rms, include_rpar=False):
    d = DRIVERS[drv_key]
    p_per_v2 = ts_coil_power_per_vrms2(d, freq_hz, include_rpar=include_rpar)
    dt_c = 0.0
    dt_m = 0.0
    Tc = np.zeros_like(ts)
    Tm = np.zeros_like(ts)
    P = np.zeros_like(ts)
    for i in range(len(ts)):
        dt = (ts[i] - ts[i - 1]) if i > 0 else (512.0 / SR)
        v_rms = out_rms[i] * d["vfs"]
        pw = (v_rms ** 2) * p_per_v2
        P[i] = pw
        ac = math.exp(-dt / d["tc"])
        am = math.exp(-dt / d["tm"])
        dt_c = ac * dt_c + (1.0 - ac) * d["rc"] * pw
        dt_m = am * dt_m + (1.0 - am) * d["rm"] * pw
        Tc[i] = d["tamb"] + dt_c + dt_m
        Tm[i] = d["tamb"] + dt_m
    return Tc, Tm, P


def simulate_thermal_law(drv_key, freq_hz, amp_db, on_s, off_s, tsoft, thard, hr, slow_rel_s, max_att_db,
                         law_params, include_rpar=False):
    """Simulate candidate closed-form thermal control law and return g_db(t), Tc(t)."""
    d = DRIVERS[drv_key]
    dt = 512.0 / SR
    n_steps = int(round((on_s + off_s) / dt))
    ts = np.arange(n_steps) * dt
    amp_on = 10.0 ** (amp_db / 20.0)
    amp_probe = 10.0 ** (-50.0 / 20.0)
    p_per_v2 = ts_coil_power_per_vrms2(d, freq_hz, include_rpar=include_rpar)
    p_in_on = ((amp_on / math.sqrt(2.0)) * d["vfs"]) ** 2 * p_per_v2
    p_in_off = ((amp_probe / math.sqrt(2.0)) * d["vfs"]) ** 2 * p_per_v2

    # Candidate law:
    # Target temperature ceiling or gain-rate law:
    # Let's test proportional-in-temp target attenuation + asymmetric attack/release slew,
    # OR PI / integral-in-temp / target-power!
    mode = law_params["mode"]
    g_db = 0.0  # <= 0
    dt_c = 0.0
    dt_m = 0.0
    g_arr = np.zeros(n_steps)
    Tc_arr = np.zeros(n_steps)
    ac = math.exp(-dt / d["tc"])
    am = math.exp(-dt / d["tm"])

    for i in range(n_steps):
        p_in = p_in_on if ts[i] < on_s else p_in_off
        Tc = d["tamb"] + dt_c + dt_m
        Tm = d["tamb"] + dt_m
        Tc_arr[i] = Tc

        if mode == "prop_ratio_power":
            # Smoothly transition target T from Tsoft toward Thard using Headroom knee,
            # or compute required power attenuation directly from (Tc, Tm, Tsoft, Thard, HR)
            # Model: when Tc > Tsoft:
            #   allowed steady-like power based on T_eff = Thard - HR * exp(...) or linear interpolation!
            # Wait: let's test the classic compressor-in-temperature law:
            #   If Tc > Tsoft: target_g_db = -slope * (Tc - Tsoft) / max(HR, 0.5) ...
            # No, if g_target = -K * (Tc - Tsoft) alone, steady state Tc depends on drive level!
            # Check our measurements first!
            pass
        elif mode == "integral_soft_hard":
            # Integral/PI attack when Tc > Tsoft, release at SlowReleaseTime when Tc < Tsoft!
            # Rate of attenuation (dB/s):
            #   attack_rate = k_att * ((Tc - Tsoft) / max(HR, hr_min)) ** p
            #   release_rate = k_rel / slow_rel_s  (in dB/s, or exponential g_lin toward 1.0 with tau=slow_rel_s!)
            k_att = law_params["k_att"]
            hr_eff = max(hr, law_params["hr_floor"])
            # Wait: at steady state, Tc = Thard? Or does Tc vary with drive level?
            if Tc > tsoft:
                # Target equilibrium: at Tc = Thard, net gain change = 0? No, if integral controller only
                # integrates (Tc - T_target), then at steady state Tc = T_target!
                # Wait: in 01b, SoftLimit=100 moved onset earlier AND steady state? Let's check!
                pass

        g_lin = 10.0 ** (g_db / 20.0)
        pw = p_in * (g_lin ** 2)
        dt_c = ac * dt_c + (1.0 - ac) * d["rc"] * pw
        dt_m = am * dt_m + (1.0 - am) * d["rm"] * pw
        g_arr[i] = g_db
    return ts, g_arr, Tc_arr


def main():
    res = {"C1_step_responses": {}, "C1_param_sweeps": {}, "C3_saturation_12dB": {}}

    # =========================================================================
    # C1.1: Drive-level step + cooldown responses (AID37 W, AID37 T, AID44 S)
    # =========================================================================
    print("=== C1.1: High-Res (10.67 ms) Step + Cooldown Responses ===")
    traces = {}
    configs = [
        ("AID37_W_m12dB", "AID37_W", 1000.0, -12.0, 30.0, 15.0, None),
        ("AID37_W_m6dB",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, None),
        ("AID37_W_m3dB",  "AID37_W", 1000.0,  -3.0, 30.0, 15.0, None),
        ("AID37_W_0dB",   "AID37_W", 1000.0,   0.0, 30.0, 15.0, None),
        ("AID37_T_m18dB", "AID37_T", 4000.0, -18.0, 30.0, 15.0, None),
        ("AID37_T_m12dB", "AID37_T", 4000.0, -12.0, 30.0, 15.0, None),
        ("AID37_T_m6dB",  "AID37_T", 4000.0,  -6.0, 30.0, 15.0, None),
        ("AID44_S_m6dB",  "AID44_S", 1000.0,  -6.0, 30.0, 20.0, None),
        ("AID44_S_m3dB",  "AID44_S", 1000.0,  -3.0, 30.0, 20.0, None),
        ("AID44_S_0dB",   "AID44_S", 1000.0,   0.0, 30.0, 20.0, None),
    ]
    for name, dk, f, adb, on_s, off_s, ep in configs:
        ts, gdb, out_rms, mpwr, hlth = run_step_cooldown(dk, f, adb, on_s, off_s, ep)
        Tc, Tm, P = integrate_foster_from_output(dk, f, ts, out_rms, include_rpar=False)
        Tc_rp, Tm_rp, P_rp = integrate_foster_from_output(dk, f, ts, out_rms, include_rpar=True)
        onset_idx = next((i for i in range(len(ts)) if ts[i] > 0.05 and ts[i] < on_s and gdb[i] < -0.05), None)
        onset_t = float(ts[onset_idx]) if onset_idx is not None else None
        onset_Tc = float(Tc[onset_idx]) if onset_idx is not None else None
        onset_Tc_rp = float(Tc_rp[onset_idx]) if onset_idx is not None else None
        i_end = int(np.argmin(np.abs(ts - (on_s - 0.5))))
        i_cool5 = int(np.argmin(np.abs(ts - (on_s + 5.0))))
        i_cool15 = int(np.argmin(np.abs(ts - (on_s + 14.5))))
        max_Tc = float(np.max(Tc[:i_end + 1]))
        print(f"  {name:15s}: onset={str(round(onset_t,3)) if onset_t else 'None':>6s}s (Tc={str(round(onset_Tc,1)) if onset_Tc else '-':>5s}/{str(round(onset_Tc_rp,1)) if onset_Tc_rp else '-':>5s}C) | g(29.5s)={gdb[i_end]:+6.2f}dB Tc={Tc[i_end]:5.1f}C (max={max_Tc:5.1f}C) | cool +5s={gdb[i_cool5]:+6.2f}dB +14.5s={gdb[i_cool15]:+6.2f}dB")
        traces[name] = (dk, f, adb, on_s, off_s, ts, gdb, Tc, Tm, P, out_rms)
        # Store downsampled (~0.25s) trace in JSON
        step = 24
        res["C1_step_responses"][name] = {
            "onset_s": round(onset_t, 4) if onset_t else None,
            "onset_Tc_noRpar": round(onset_Tc, 2) if onset_Tc else None,
            "onset_Tc_withRpar": round(onset_Tc_rp, 2) if onset_Tc_rp else None,
            "g_end_db": round(float(gdb[i_end]), 4),
            "Tc_end_noRpar": round(float(Tc[i_end]), 2),
            "Tc_end_withRpar": round(float(Tc_rp[i_end]), 2),
            "Tm_end_noRpar": round(float(Tm[i_end]), 2),
            "max_Tc_noRpar": round(max_Tc, 2),
            "g_cool_5s_db": round(float(gdb[i_cool5]), 4),
            "g_cool_14p5s_db": round(float(gdb[i_cool15]), 4),
            "t_grid": [round(float(x), 3) for x in ts[::step]],
            "g_grid": [round(float(x), 3) for x in gdb[::step]],
            "Tc_grid": [round(float(x), 2) for x in Tc[::step]],
        }

    # =========================================================================
    # C1.2: Parameter Sweeps (SoftLimit, HardLimit, Headroom, SlowRelease, MaxAtten, RateFactor)
    # =========================================================================
    print("\n=== C1.2: Parameter Sweeps on AID37_W (-6 dBFS, 1 kHz, 30s ON + 15s OFF) ===")
    sweeps = [
        ("baseline", {}),
        ("Soft100_Hard135", {ch_pid(0, LO_TSOFT): 100.0, ch_pid(0, LO_THARD): 135.0}),
        ("Soft120_Hard150", {ch_pid(0, LO_TSOFT): 120.0, ch_pid(0, LO_THARD): 150.0}),
        ("Soft100_Hard150", {ch_pid(0, LO_TSOFT): 100.0, ch_pid(0, LO_THARD): 150.0}),
        ("HR_0",  {ch_pid(0, LO_HEADROOM): 0.0}),
        ("HR_2",  {ch_pid(0, LO_HEADROOM): 2.0}),
        ("HR_10", {ch_pid(0, LO_HEADROOM): 10.0}),
        ("HR_20", {ch_pid(0, LO_HEADROOM): 20.0}),
        ("SlowRel_1s",   {PID_SLOW_REL: 1000.0}),
        ("SlowRel_5s",   {PID_SLOW_REL: 5000.0}),
        ("SlowRel_20s",  {PID_SLOW_REL: 20000.0}),
        ("SlowRel_100s", {PID_SLOW_REL: 100000.0}),
        ("MaxAtt_6dB",   {ch_pid(0, LO_MAX_TEMP_ATT): 6.0}),
        ("MaxAtt_24dB",  {ch_pid(0, LO_MAX_TEMP_ATT): 24.0}),
        ("RateFactor_1", {PID_TEMP_RATE: 1.0}),
        ("RateFactor_2", {PID_TEMP_RATE: 2.0}),
    ]
    for sname, ep in sweeps:
        ts, gdb, out_rms, mpwr, hlth = run_step_cooldown("AID37_W", 1000.0, -6.0, 30.0, 15.0, ep)
        Tc, Tm, P = integrate_foster_from_output("AID37_W", 1000.0, ts, out_rms, include_rpar=False)
        onset_idx = next((i for i in range(len(ts)) if ts[i] > 0.05 and ts[i] < 30.0 and gdb[i] < -0.05), None)
        onset_t = float(ts[onset_idx]) if onset_idx is not None else None
        onset_Tc = float(Tc[onset_idx]) if onset_idx is not None else None
        i5 = int(np.argmin(np.abs(ts - 5.0)))
        i10 = int(np.argmin(np.abs(ts - 10.0)))
        i29 = int(np.argmin(np.abs(ts - 29.5)))
        ic5 = int(np.argmin(np.abs(ts - 35.0)))
        ic14 = int(np.argmin(np.abs(ts - 44.5)))
        print(f"  {sname:16s}: onset={str(round(onset_t,2)) if onset_t else '-':>5s}s (Tc={str(round(onset_Tc,1)) if onset_Tc else '-':>5s}C) | g(5,10,29.5s)=({gdb[i5]:+5.2f},{gdb[i10]:+5.2f},{gdb[i29]:+5.2f})dB | Tc(5,10,29.5)=({Tc[i5]:5.1f},{Tc[i10]:5.1f},{Tc[i29]:5.1f})C | cool(+5,+14.5s)=({gdb[ic5]:+5.2f},{gdb[ic14]:+5.2f})dB")
        res["C1_param_sweeps"][sname] = {
            "onset_s": round(onset_t, 4) if onset_t else None,
            "onset_Tc": round(onset_Tc, 2) if onset_Tc else None,
            "g_5s": round(float(gdb[i5]), 4), "g_10s": round(float(gdb[i10]), 4), "g_29p5s": round(float(gdb[i29]), 4),
            "Tc_5s": round(float(Tc[i5]), 2), "Tc_10s": round(float(Tc[i10]), 2), "Tc_29p5s": round(float(Tc[i29]), 2),
            "g_cool5s": round(float(gdb[ic5]), 4), "g_cool14p5s": round(float(gdb[ic14]), 4),
            "t_grid": [round(float(x), 3) for x in ts[::24]],
            "g_grid": [round(float(x), 3) for x in gdb[::24]],
            "Tc_grid": [round(float(x), 2) for x in Tc[::24]],
        }

    # =========================================================================
    # C3: MaxTemperatureAttenuation = 12 dB Saturation / Burnout Test!
    # =========================================================================
    print("\n=== C3: MaxTemperatureAttenuation=12 dB Saturation Test (120 s Extreme Overdrive!) ===")
    for cname, dk, f, adb, use_defaults in [
        ("AID37_Tweeter_4kHz_0dB_TempOnly_120s", "AID37_T", 4000.0, 0.0, False),
        ("AID37_Tweeter_4kHz_0dB_AllDefaults_120s", "AID37_T", 4000.0, 0.0, True),
        ("AID37_Woofer_1kHz_0dB_TempOnly_120s", "AID37_W", 1000.0, 0.0, False),
    ]:
        d = DRIVERS[dk]
        dur = 120.0
        N = int(dur * SR)
        t = np.arange(N, dtype=np.float64) / SR
        x = np.zeros((N, d["nch"]), dtype=np.float32)
        amp = 0.99 * (10.0 ** (adb / 20.0))
        x[:, d["ch"]] = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
        prm = {PID_ENABLE_CL: 0} if use_defaults else base_temp_only()
        rows = run_lsm_csv(d["aid"], d["nch"], x, prm, log_stride=8)
        ts = np.array([r["time_s"] for r in rows])
        out_rms = np.array([r[f"out_rms_{d['ch']}"] for r in rows])
        hlth = np.array([r["lsm_health"] for r in rows])
        mpwr = np.array([r["lsm_model_pwr"] for r in rows])
        ref_rms = amp / math.sqrt(2.0)
        gdb = 20.0 * np.log10(np.maximum(out_rms, 1e-12) / ref_rms)
        Tc, Tm, P = integrate_foster_from_output(dk, f, ts, out_rms, include_rpar=False)
        # Also compute T_coil with R_dc(T) copper self-limiting!
        dt_c_r, dt_m_r = 0.0, 0.0
        alpha50 = 0.0037105 / (1.0 + 0.0037105 * 30.0)
        Tc_rdcT = np.zeros_like(ts)
        for i in range(len(ts)):
            dt_s = (ts[i] - ts[i - 1]) if i > 0 else (8 * 512.0 / SR)
            Tcur = d["tamb"] + dt_c_r + dt_m_r
            r_hot = d["rdc"] * (1.0 + alpha50 * (Tcur - 50.0))
            pw_hot = ((out_rms[i] * d["vfs"]) ** 2) / r_hot
            ac = math.exp(-dt_s / d["tc"]); am = math.exp(-dt_s / d["tm"])
            dt_c_r = ac * dt_c_r + (1.0 - ac) * d["rc"] * pw_hot
            dt_m_r = am * dt_m_r + (1.0 - am) * d["rm"] * pw_hot
            Tc_rdcT[i] = d["tamb"] + dt_c_r + dt_m_r

        pts = {}
        for tq in [1.0, 5.0, 15.0, 30.0, 60.0, 119.0]:
            idx = int(np.argmin(np.abs(ts - tq)))
            pts[f"t={int(tq)}s"] = {
                "gain_db": round(float(gdb[idx]), 3),
                "P_elec_W": round(float(P[idx]), 4),
                "Tc_coldR_C": round(float(Tc[idx]), 1),
                "Tc_hotR_C": round(float(Tc_rdcT[idx]), 1),
                "Tm_coldR_C": round(float(Tm[idx]), 1),
                "health": int(hlth[idx]),
            }
        print(f"  {cname:42s}: g(5s,30s,119s)=({pts['t=5s']['gain_db']:+.2f},{pts['t=30s']['gain_db']:+.2f},{pts['t=119s']['gain_db']:+.2f})dB | Tc_coldR(119s)={pts['t=119s']['Tc_coldR_C']}C Tc_hotR={pts['t=119s']['Tc_hotR_C']}C | health_max={int(np.max(hlth))}")
        res["C3_saturation_12dB"][cname] = {"min_gain_db": round(float(np.min(gdb[2:])), 3), "max_health": int(np.max(hlth)), "points": pts}

    # Also test 0 dBFS 4 kHz sine through the FULL 10-stage macOS AID37 stack (host at mvsc=1.0) for 60s!
    print("\n=== C3.2: 0 dBFS 4 kHz Sine Through FULL 10-Stage macOS AID37 Chain (mvsc=1.0, 60 s) ===")
    with tempfile.TemporaryDirectory(prefix="expC_full_") as td:
        dur = 60.0
        N = int(dur * SR)
        t = np.arange(N, dtype=np.float64) / SR
        x2 = np.zeros((N, 2), dtype=np.float32)
        s4k = (0.99 * np.sin(2 * np.pi * 4000.0 * t)).astype(np.float32)
        x2[:, 0] = s4k; x2[:, 1] = s4k
        in_p = os.path.join(td, "in2.f32")
        out_p = os.path.join(td, "out4.f32")
        x2.tofile(in_p)
        # Check host CLI usage first or run with standard flags
        proc = subprocess.run([FULL_HOST, "-i", in_p, "-o", out_p, "-v", "1.0"], capture_output=True, text=True)
        if proc.returncode == 0 and os.path.exists(out_p):
            y4 = np.fromfile(out_p, dtype=np.float32).reshape(-1, 4)
            # Compute 1s RMS & Foster T_coil for ch2 (LT)
            dt_c, dt_m = 0.0, 0.0
            d = DRIVERS["AID37_T"]
            sec_log = []
            for s in range(60):
                seg = y4[s * SR:(s + 1) * SR, 2].astype(np.float64)
                rms = float(np.sqrt(np.mean(seg ** 2)))
                pk = float(np.max(np.abs(seg)))
                pw = ((rms * d["vfs"]) ** 2) * ts_coil_power_per_vrms2(d, 4000.0)
                ac = math.exp(-1.0 / d["tc"]); am = math.exp(-1.0 / d["tm"])
                dt_c = ac * dt_c + (1.0 - ac) * d["rc"] * pw
                dt_m = am * dt_m + (1.0 - am) * d["rm"] * pw
                sec_log.append({"sec": s + 1, "lt_rms": round(rms, 5), "lt_pk": round(pk, 5), "P_w": round(pw, 4),
                                "Tc": round(d["tamb"] + dt_c + dt_m, 1), "Tm": round(d["tamb"] + dt_m, 1)})
            print(f"  Full 10-stage macOS AID37 (0dBFS 4kHz, 60s): s=1 -> pk={sec_log[0]['lt_pk']:.4f} P={sec_log[0]['P_w']:.3f}W Tc={sec_log[0]['Tc']}C | s=10 -> P={sec_log[9]['P_w']:.3f}W Tc={sec_log[9]['Tc']}C | s=60 -> pk={sec_log[-1]['lt_pk']:.4f} P={sec_log[-1]['P_w']:.3f}W Tc={sec_log[-1]['Tc']}C Tm={sec_log[-1]['Tm']}C")
            res["C3_saturation_12dB"]["full_10stage_AID37_4kHz_0dB_60s"] = {
                "s1": sec_log[0], "s5": sec_log[4], "s10": sec_log[9], "s30": sec_log[29], "s60": sec_log[-1]
            }
        else:
            print(f"  WARN: FULL_HOST failed rc={proc.returncode}: {proc.stderr[:300]}")
            res["C3_saturation_12dB"]["full_10stage_error"] = proc.stderr[:300]

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
