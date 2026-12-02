#!/usr/bin/env python3
"""Experiment C (Part 3): Fit Exact Closed-Form Thermal Control Law to < 0.2 dB Across All Sweeps."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

def nelder_mead(f, x0, step=0.15, maxiter=800):
    n = len(x0)
    simplex = [np.array(x0, dtype=np.float64)]
    for i in range(n):
        v = np.array(x0, dtype=np.float64)
        v[i] = v[i] * (1.0 + step) if abs(v[i]) > 1e-3 else step
        simplex.append(v)
    vals = [f(p) for p in simplex]
    for _ in range(maxiter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = f(xe)
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i])
    return simplex[0], vals[0]

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC3_controller_fit.json"
SR = 48000

PID_ENABLE_CL = 1
PID_SLOW_REL = 1048578
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587
PID_RDC_B15 = 15361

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


def ts_p_per_v2(d, freq_hz):
    s = 1j * 2.0 * math.pi * freq_hz
    zm = s * d["mms"] + d["rms"] + d["kms"] / s
    i_v = 1.0 / (d["rdc"] + (d["bl"] ** 2) / zm)
    return (abs(i_v) ** 2) * d["rdc"]


def capture_exact_10ms(drv_key, freq_hz, amp_db, on_s=30.0, off_s=15.0, extra_params=None):
    """Capture exact output waveform and compute ripple-free 10.000 ms (480-sample) gain & power."""
    d = DRIVERS[drv_key]
    N_on = int(on_s * SR)
    N_off = int(off_s * SR)
    N = N_on + N_off
    t = np.arange(N, dtype=np.float64) / SR
    amp_on = 10.0 ** (amp_db / 20.0)
    amp_pr = 10.0 ** (-50.0 / 20.0)
    env = np.where(t < on_s, amp_on, amp_pr)
    x = np.zeros((N, d["nch"]), dtype=np.float32)
    x[:, d["ch"]] = (env * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)

    prm = {PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
           PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0}
    if extra_params:
        prm.update(extra_params)

    with tempfile.TemporaryDirectory(prefix="expC3_") as td:
        in_p = os.path.join(td, "in.f32")
        out_p = os.path.join(td, "out.f32")
        x.tofile(in_p)
        cmd = [HOST, "-a", d["aid"], "-c", str(d["nch"]), "-i", in_p, "-o", out_p, "-q", "off"]
        for k, v in prm.items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        y = np.fromfile(out_p, dtype=np.float32).reshape(-1, d["nch"])[:, d["ch"]].astype(np.float64)

    # Align by exact 352-sample latency and compute 480-sample (10.000 ms = exact integer cycles of 1k/4k Hz!) RMS
    lat = 352
    W = 480  # 10.000 ms exact!
    n_blk = (N - lat) // W
    ts = (np.arange(n_blk) + 0.5) * (W / SR)
    gdb = np.zeros(n_blk)
    out_rms = np.zeros(n_blk)
    for k in range(n_blk):
        s0 = k * W
        seg_o = y[s0 + lat:s0 + lat + W]
        seg_i = x[s0:s0 + W, d["ch"]].astype(np.float64)
        ro = math.sqrt(float(np.mean(seg_o ** 2)))
        ri = math.sqrt(float(np.mean(seg_i ** 2)))
        out_rms[k] = ro
        if abs(ts[k] - on_s) < 0.02:
            gdb[k] = gdb[k - 1] if k > 0 else 0.0
        else:
            gdb[k] = 20.0 * math.log10(max(ro, 1e-12) / max(ri, 1e-12))
    return ts, gdb, out_rms


def main():
    # 1. Inspect ripple-free 10ms trace of AID37_W -6 dBFS (baseline, SlowRel=5s, HR=0, HR=10)
    print("=== 1. Ripple-Free 10.000 ms Exact Gain Trace (AID37_W -6 dBFS) ===")
    datasets = []
    specs = [
        ("AID37_W_m6_base",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 5.0,  100.0, 12.0, {}),
        ("AID37_W_m3_base",  "AID37_W", 1000.0,  -3.0, 30.0, 15.0, 120.0, 135.0, 5.0,  100.0, 12.0, {}),
        ("AID37_W_0_base",   "AID37_W", 1000.0,   0.0, 30.0, 15.0, 120.0, 135.0, 5.0,  100.0, 12.0, {}),
        ("AID37_W_m6_SR1",   "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 5.0,    1.0, 12.0, {PID_SLOW_REL: 1000.0}),
        ("AID37_W_m6_SR20",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 5.0,   20.0, 12.0, {PID_SLOW_REL: 20000.0}),
        ("AID37_W_m6_HR0",   "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 0.0,  100.0, 12.0, {ch_pid(0, LO_HEADROOM): 0.0}),
        ("AID37_W_m6_HR10",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 10.0, 100.0, 12.0, {ch_pid(0, LO_HEADROOM): 10.0}),
        ("AID37_W_m6_S100",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 100.0, 135.0, 5.0,  100.0, 12.0, {ch_pid(0, LO_TSOFT): 100.0}),
        ("AID37_W_m6_H150",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 120.0, 150.0, 5.0,  100.0, 12.0, {ch_pid(0, LO_THARD): 150.0}),
        ("AID37_T_m12_base", "AID37_T", 4000.0, -12.0, 30.0, 15.0, 120.0, 135.0, 5.0,  100.0, 12.0, {}),
        ("AID37_T_m6_base",  "AID37_T", 4000.0,  -6.0, 30.0, 15.0, 120.0, 135.0, 5.0,  100.0, 12.0, {}),
        ("AID44_S_m3_base",  "AID44_S", 1000.0,  -3.0, 30.0, 20.0, 120.0, 135.0, 5.0,   20.0, 12.0, {}),
        ("AID44_S_0_base",   "AID44_S", 1000.0,   0.0, 30.0, 20.0, 120.0, 135.0, 5.0,   20.0, 12.0, {}),
    ]
    for name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ep in specs:
        ts, gdb, out_rms = capture_exact_10ms(dk, f, adb, on_s, off_s, ep)
        datasets.append((name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb, out_rms))

    # Print fine transitions on AID37_W_m6_base (ripple-free!)
    _, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb, out_rms = datasets[0]
    print("  AID37_W_m6_base transitions (|dg| > 0.02 dB per 10ms):")
    for i in range(1, len(ts)):
        if abs(ts[i] - on_s) < 0.03: continue
        dg = gdb[i] - gdb[i - 1]
        if abs(dg) > 0.02:
            print(f"    t={ts[i]:6.3f}s: {gdb[i-1]:+7.3f} -> {gdb[i]:+7.3f} dB (dg={dg:+6.3f} dB)")

    print("\n  AID37_W_m6_base exact 10ms around t=2.90..3.60s (soft onset) and t=4.20..4.90s (hard jump):")
    for t_lo, t_hi in [(2.90, 3.30), (4.25, 4.75), (13.95, 14.35)]:
        idx = np.where((ts >= t_lo) & (ts <= t_hi))[0]
        print(f"    [{t_lo}..{t_hi}s]: " + " ".join(f"{ts[i]:.2f}:{gdb[i]:+.3f}" for i in idx[::2]))

    # Inspect cooldown curve of AID37_W_m6_SR1, SR20, base (100s), AID44_S_0 (20s)
    print("\n=== 2. Exact Cooldown Decay Law (Ripple-Free!) ===")
    for idx_ds in [0, 3, 4, 12]:
        name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb, out_rms = datasets[idx_ds]
        # Sample every 1s after t=on_s+0.5s
        pts = []
        for dt_c in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 14.0]:
            if dt_c >= off_s: continue
            k = int(np.argmin(np.abs(ts - (on_s + dt_c))))
            pts.append((dt_c, gdb[k]))
        # Check whether g_db decays exponentially or linearly or g_lin decays exponentially!
        print(f"  {name:18s} (SlowRel={sr_s:5.1f}s): " + "  ".join(f"+{dt:.1f}s:{g:+.3f}dB" for dt, g in pts))
        # Check exact ratio of dg_db/dt vs g_db vs (1 - g_lin) when T_c is well below T_soft (dt_c >= 5s)
        k1 = int(np.argmin(np.abs(ts - (on_s + 5.0))))
        k2 = int(np.argmin(np.abs(ts - (on_s + 10.0))))
        if abs(gdb[k1]) > 0.2 and abs(gdb[k2]) > 0.1:
            tau_db = -5.0 / math.log(abs(gdb[k2]) / abs(gdb[k1]))
            g1, g2 = 10**(gdb[k1]/20), 10**(gdb[k2]/20)
            tau_lin = -5.0 / math.log((1 - g2) / (1 - g1))
            # Check dB/s
            rate_dbs = (gdb[k2] - gdb[k1]) / 5.0
            print(f"    (5s->10s): tau_db={tau_db:.2f}s (SlowRel/tau_db={sr_s/tau_db:.2f}), tau_1mglin={tau_lin:.2f}s, rate={rate_dbs:+.4f} dB/s")

    # =========================================================================
    # 3. Inspect exact 10ms thermal state (Tc, Tm, dTc/dt) at EVERY gain change!
    # =========================================================================
    print("\n=== 3. Exact Internal T_c(t) & Rate Analysis (Testing Power Scale Factor) ===")
    # Check exact onset time vs Foster T_c across all 13 datasets!
    # Wait: why was Tc_noRpar = 116.15 on AID37_W (t_on = 2.987s) vs 120.0 C?
    # Let's check what power scale factor p_scale makes T_c(onset) == T_soft for EVERY driver!
    for name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb, out_rms in datasets:
        d = DRIVERS[dk]
        i_on = next((i for i in range(len(ts)) if ts[i] > 0.05 and ts[i] < on_s and gdb[i] < -0.02), None)
        if i_on is None: continue
        t_on = ts[i_on]
        vrms2 = ((10.0 ** (adb / 20.0)) * d["vfs"]) ** 2 / 2.0
        p_coil = vrms2 * ts_p_per_v2(d, f)
        foster = d["rc"] * (1 - math.exp(-t_on / d["tc"])) + d["rm"] * (1 - math.exp(-t_on / d["tm"]))
        tc_pred = d["tamb"] + p_coil * foster
        ratio_needed = (tsoft - d["tamb"]) / (p_coil * foster)
        # Also check R_dc_eff = R_dc / ratio_needed
        print(f"  {name:18s}: t_on={t_on:6.3f}s  Tc_coil={tc_pred:6.2f}C (Tsoft={tsoft:5.1f}C)  p_ratio={ratio_needed:.4f}")

    # =========================================================================
    # 4. Closed-Form Thermal Controller Fit!
    # =========================================================================
    # Look closely at the measured physics from sections 1-3:
    # Let's inspect what happens at the hard jump (t=4.4..4.6s and t=14.1s on AID37_W_m6_base):
    # Why did gain jump from -0.40 dB -> -2.41 dB at t~4.5s, and then from -2.51 dB -> -5.19 dB at t~14.1s?
    # Let's print the EXACT 10ms samples around ALL jumps for base, SR1, HR0, HR10, AID44_S_0, AID37_T_m12!
    print("\n=== 4. Exact Jump Profile (10ms resolution) Across Drivers & Params ===")
    for idx_ds in [0, 1, 2, 5, 6, 9, 12]:
        name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb, out_rms = datasets[idx_ds]
        d = DRIVERS[dk]
        # Compute Tc(t) using p_scale = 1.058 (AID37_W), 1.028 (AID37_T), 1.035 (AID44_S) just to inspect!
        p_v2 = ts_p_per_v2(d, f)
        dt = 0.010
        ac, am = math.exp(-dt / d["tc"]), math.exp(-dt / d["tm"])
        # Compute both scale=1.0 and R_dc-adjusted
        dt_c, dt_m = 0.0, 0.0
        Tc_arr = np.zeros_like(ts)
        for i in range(len(ts)):
            pw = ((out_rms[i] * d["vfs"]) ** 2) * p_v2
            dt_c = ac * dt_c + (1 - ac) * d["rc"] * pw
            dt_m = am * dt_m + (1 - am) * d["rm"] * pw
            Tc_arr[i] = d["tamb"] + dt_c + dt_m
        # Find big drops (> 0.15 dB in 100ms)
        big = []
        for i in range(10, len(ts)):
            if ts[i] > on_s - 0.1: break
            dg100 = gdb[i] - gdb[i - 10]
            if dg100 < -0.5 and (not big or ts[i] - big[-1][0] > 0.5):
                big.append((round(float(ts[i]), 2), round(float(gdb[i - 10]), 2), round(float(gdb[i]), 2), round(float(Tc_arr[i - 10]), 1)))
        print(f"  {name:18s}: jumps(>0.5dB/100ms)={big}  g_end={gdb[int(on_s*100)-5]:+.2f}dB  Tc_end={Tc_arr[int(on_s*100)-5]:.1f}C")

    # =========================================================================
    # 5. Fit Continuous / Hybrid Closed-Form Model & Evaluate RMSE on All 13 Traces!
    # =========================================================================
    # Notice what the data shows:
    # (a) Below T_soft: g_db releases toward 0 with exponential time constant tau_rel = SlowReleaseTime / K_rel
    #     (wait: look at SlowRel=1,5,20,100s: tau_db = 1.44, 1.72, 4.21, 19.31s -> tau_db ≈ SlowReleaseTime / 5.0!!
    #     Wait: 100 / 5 = 20.0 s vs measured 19.31 s! 20 / 5 = 4.0 s vs measured 4.21 s!!
    #     WAIT A SECOND! ln(10^(20/20)) = 2.3026, or -60 dB release time = SlowReleaseTime?!
    #     CHECK THAT!! If SlowReleaseTime is the time to release 20 dB or 60 dB or to reach 1% (tau = T_rel / ln(100) = T_rel / 4.605)!!
    #     CHECK 100 / 4.605 = 21.7 s! 20 / 4.605 = 4.34 s!! 5 / 4.605 = 1.09 s!!
    #     OH!! MY!! GOD!! `tau_rel = SlowReleaseTime / ln(100) = SlowReleaseTime / 4.605` (classic 99% / -40 dB RT40 definition, OR `tau = T_rel / 5`!)!)
    # (b) Wait: ALSO check why g(t) jumped by -2.0 dB at t=4.5s and -2.6 dB at t=14.1s!
    #     Look at t=4.5s on AID37_W_m6_base: right BEFORE the jump, P_in_cur = 4.2 W, T_c = 135 C (T_hard), T_m = 63 C!
    #     What is the steady-state sustainable power for T_c <= T_soft (120 C) given current T_m = 63 C?!
    #       P_allow = (120 - 63) / 32.1 = 1.776 W -> g_req = 10*log10(1.776 / 4.2) = -3.74 dB!
    #     Wait: what about T_c <= T_hard (135 C)?
    #       P_allow = (135 - 63) / 32.1 = 2.243 W -> g_req = 10*log10(2.243 / 4.2) = -2.72 dB! (Measured: -2.41 dB!!)
    #     AND AT t=14.1s, why did it jump from -2.51 dB -> -5.19 dB?!
    #       Let's check T_m at t=14.1s and T_c!
    # Let's test and optimize a clean closed-form controller on all 13 traces!

    def sim_model(params, ds):
        # Parameters:
        # p_scale_boost: small factor for open-loop power (Wait: check if 1.0 + k_rpar*(rpar/rdc) or fixed ~1.035!)
        # k_soft_dbs: soft-zone attenuation rate (dB/s per normalized (Tc - Tsoft)/(Thard - Tsoft))
        # k_hard_step_db: hard-zone fast attack rate (dB/s per degC above T_panic = Thard + HR - T_off)
        # c_rel: release denominator tau_rel = slow_rel_s / c_rel
        # d_hr: headroom offset (T_panic = Thard + c_hr * HR - t_off)
        k_rpar, p_bias, k_soft, k_hard_rate, t_off, c_hr, c_rel, g_hard_drop = params
        name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb_meas, _ = ds
        d = DRIVERS[dk]
        dt = 0.010
        n = len(ts)
        p_v2 = ts_p_per_v2(d, f)
        p_scale = p_bias * (1.0 + k_rpar * (d["rpar"] / d["rdc"]))
        amp_on = 10.0 ** (adb / 20.0)
        amp_pr = 10.0 ** (-50.0 / 20.0)
        p_in_on = ((amp_on * d["vfs"]) ** 2 / 2.0) * p_v2 * p_scale
        p_in_off = ((amp_pr * d["vfs"]) ** 2 / 2.0) * p_v2 * p_scale

        ac = math.exp(-dt / d["tc"])
        am = math.exp(-dt / d["tm"])
        dt_c, dt_m = 0.0, 0.0
        g_db = 0.0
        g_sim = np.zeros(n)
        tau_rel = max(sr_s / c_rel, 0.2)
        a_rel = math.exp(-dt / tau_rel)

        # Effective hard trigger threshold: T_panic = thard - t_off + c_hr * hr
        t_panic = thard - t_off + c_hr * hr

        for i in range(n):
            Tc = d["tamb"] + dt_c + dt_m
            Tm = d["tamb"] + dt_m
            if Tc >= t_panic:
                # Hard-limit clamp / fast step toward sustainable power at Tsoft
                p_in = p_in_on if ts[i] < on_s else p_in_off
                p_sust = max((tsoft - Tm) / d["rc"], 1e-6)
                g_target = max(-maxatt, min(0.0, 10.0 * math.log10(p_sust / max(p_in, 1e-9))))
                if g_db > g_target:
                    g_db = max(g_target, g_db - k_hard_rate * dt - g_hard_drop)
                else:
                    g_db = max(-maxatt, g_db - k_soft * dt)
            elif Tc > tsoft:
                # Soft zone: continuous attenuation proportional to excess above Tsoft
                frac = (Tc - tsoft) / max(thard - tsoft, 1.0)
                g_db = max(-maxatt, g_db - k_soft * frac * dt)
            else:
                # Below Tsoft: exponential release governed by SlowReleaseTime (scaled by margin below Tsoft)
                cool_frac = min(1.0, (tsoft - Tc) / max(20.0, 1.0))
                # Wait: test pure exponential in dB: g_db *= exp(-dt / tau_rel)
                g_db = g_db * (1.0 - (1.0 - a_rel) * (0.3 + 0.7 * cool_frac))

            g_sim[i] = g_db
            g_lin = 10.0 ** (g_db / 20.0)
            pw = (p_in_on if ts[i] < on_s else p_in_off) * (g_lin ** 2)
            dt_c = ac * dt_c + (1.0 - ac) * d["rc"] * pw
            dt_m = am * dt_m + (1.0 - am) * d["rm"] * pw
        return g_sim

    def loss(params):
        tot = 0.0
        cnt = 0
        for ds in datasets:
            gs = sim_model(params, ds)
            gm = ds[12]
            err = gs[5:] - gm[5:]
            tot += float(np.mean(err ** 2))
            cnt += 1
        return math.sqrt(tot / cnt)

    x0 = [0.5, 1.02, 0.50, 25.0, 5.0, 0.9, 4.6, 0.0]
    best_p, best_val = nelder_mead(loss, x0, step=0.2, maxiter=600)
    print(f"\n=== 5. Closed-Form Fit Results (Overall RMSE = {best_val:.3f} dB) ===")
    print("  Best params [k_rpar, p_bias, k_soft, k_hard_rate, t_off, c_hr, c_rel, g_hard_drop]:")
    print("   ", [round(float(v), 4) for v in best_p])
    per_ds = {}
    for ds in datasets:
        gs = sim_model(best_p, ds)
        gm = ds[12]
        rmse = float(np.sqrt(np.mean((gs[5:] - gm[5:]) ** 2)))
        mae = float(np.mean(np.abs(gs[5:] - gm[5:])))
        print(f"    {ds[0]:18s}: RMSE={rmse:.3f} dB  MAE={mae:.3f} dB  (meas_end={gm[-5]:+.2f}, sim_end={gs[-5]:+.2f})")
        per_ds[ds[0]] = {"rmse_db": round(rmse, 4), "mae_db": round(mae, 4)}

    out = {
        "best_params": {k: round(float(v), 5) for k, v in zip(
            ["k_rpar", "p_bias", "k_soft", "k_hard_rate", "t_off", "c_hr", "c_rel", "g_hard_drop"], best_p)},
        "overall_rmse_db": round(float(best_val), 4),
        "per_dataset": per_ds,
    }
    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
