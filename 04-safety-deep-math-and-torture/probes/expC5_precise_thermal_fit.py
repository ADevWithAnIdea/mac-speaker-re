#!/usr/bin/env python3
"""Experiment C (Part 5): Physics-Anchored Closed-Form Thermal Control Law Fit (Target < 0.2 dB)."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC5_precise_fit.json"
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
                    rc=32.1, tc=4.70, rm=20.0, tm=66.5, tamb=50.0, p_scale=1.0612),
    "AID37_T": dict(aid="AID37", nch=4, ch=2, vfs=11.89, rdc=3.546,    rpar=0.268, bl=0.213,    mms=0.042e-3, rms=0.0966,   kms=8875.0,
                    rc=140.0, tc=1.47, rm=200.0, tm=52.0, tamb=50.0, p_scale=1.0336),
    "AID44_S": dict(aid="AID44", nch=2, ch=0, vfs=7.30,  rdc=4.200,    rpar=0.100, bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0,
                    rc=38.0, tc=3.30, rm=26.0, tm=100.0, tamb=50.0, p_scale=1.0335),
}

def ts_p_per_v2(d, freq_hz):
    s = 1j * 2.0 * math.pi * freq_hz
    zm = s * d["mms"] + d["rms"] + d["kms"] / s
    i_v = 1.0 / (d["rdc"] + (d["bl"] ** 2) / zm)
    return (abs(i_v) ** 2) * d["rdc"]


def capture_10ms(drv_key, freq_hz, amp_db, on_s=30.0, off_s=15.0, extra_params=None):
    d = DRIVERS[drv_key]
    N_on = int(on_s * SR); N_off = int(off_s * SR); N = N_on + N_off
    t = np.arange(N, dtype=np.float64) / SR
    amp_on = 10.0 ** (amp_db / 20.0); amp_pr = 10.0 ** (-50.0 / 20.0)
    env = np.where(t < on_s, amp_on, amp_pr)
    x = np.zeros((N, d["nch"]), dtype=np.float32)
    x[:, d["ch"]] = (env * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    prm = {PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
           PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0}
    if extra_params: prm.update(extra_params)
    with tempfile.TemporaryDirectory(prefix="expC5_") as td:
        in_p = os.path.join(td, "in.f32"); out_p = os.path.join(td, "out.f32")
        x.tofile(in_p)
        cmd = [HOST, "-a", d["aid"], "-c", str(d["nch"]), "-i", in_p, "-o", out_p, "-q", "off"]
        for k, v in prm.items(): cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        y = np.fromfile(out_p, dtype=np.float32).reshape(-1, d["nch"])[:, d["ch"]].astype(np.float64)
    lat, W = 352, 480
    n_blk = (N - lat) // W
    ts = (np.arange(n_blk) + 0.5) * (W / SR)
    gdb = np.zeros(n_blk)
    for k in range(n_blk):
        s0 = k * W
        ro = math.sqrt(float(np.mean(y[s0 + lat:s0 + lat + W] ** 2)))
        ri = math.sqrt(float(np.mean(x[s0:s0 + W, d["ch"]].astype(np.float64) ** 2)))
        gdb[k] = gdb[k - 1] if (abs(ts[k] - on_s) < 0.02 and k > 0) else 20.0 * math.log10(max(ro, 1e-12) / max(ri, 1e-12))
    return ts, gdb


def sim_anchored(p, ds):
    """
    Physics-anchored 2-stage thermal controller:
      - Exact 2-node Foster RC anchored to measured onset p_scale.
      - Regime 1 (Soft zone: T_soft <= T_c < T_hard_eff):
          discrete/continuous gentle ramp of `k_soft` dB across (T_c - T_soft)/(T_hard - T_soft),
          plus slow integral creep `k_int` dB/s.
      - Regime 2 (Hard ceiling: T_c >= T_hard + c_hr * HR):
          multiplicative step-cut `-jump_db` (20 ms smoothing) with `debounce_s` holdoff.
      - Regime 3 (Release):
          Below T_soft: 1st-order exponential release on linear gain `g_lin -> 1.0` with
          effective time constant `tau_eff = SlowReleaseTime / ln(100) + tau_floor`
          (Wait: remember SlowRel=1s STILL took ~5s because of `tau_floor` / `T_c` cooling!)
          In soft zone (when above g_cmd): slower release scaled by `(T_hard_eff - T_c)/(T_hard_eff - T_soft)`.
    """
    soft_db, k_int, jump_db, c_hr, tau_div, tau_floor, soft_rel_pow, debounce_s = p
    name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb_meas = ds
    d = DRIVERS[dk]
    dt = 0.010; n = len(ts)
    p_v2 = ts_p_per_v2(d, f)
    p_in_on = ((10.0**(adb/20.0) * d["vfs"])**2 / 2.0) * p_v2 * d["p_scale"]
    p_in_off = ((10.0**(-50.0/20.0) * d["vfs"])**2 / 2.0) * p_v2 * d["p_scale"]
    ac, am = math.exp(-dt / d["tc"]), math.exp(-dt / d["tm"])
    tau_rel = sr_s / tau_div + tau_floor
    a_att = math.exp(-dt / 0.015)
    g_min = 10.0 ** (-maxatt / 20.0)
    t_panic = thard + c_hr * hr
    dt_c, dt_m = 0.0, 0.0
    g_lin = 1.0; g_cmd = 1.0; last_j = -10.0
    out = np.zeros(n)
    for i in range(n):
        Tc = d["tamb"] + dt_c + dt_m
        if Tc >= t_panic:
            if ts[i] - last_j >= debounce_s:
                g_cmd = max(g_min, g_cmd * (10.0 ** (-jump_db / 20.0)))
                last_j = ts[i]
        elif Tc >= tsoft:
            span = max(thard - tsoft, 1.0)
            frac = max(0.0, (Tc - tsoft) / span)
            g_soft = max(g_min, 10.0 ** (-soft_db * frac / 20.0))
            if g_cmd > g_soft:
                g_cmd = g_soft
            else:
                # Slow release toward g_soft while inside soft zone, modulated by margin to panic
                margin = max(0.0, (t_panic - Tc) / max(t_panic - tsoft, 1.0))
                rate = (margin ** soft_rel_pow) / tau_rel
                g_cmd = g_soft - math.exp(-dt * rate) * (g_soft - g_cmd)
            if k_int > 0 and Tc > thard - 2.0:
                g_cmd = max(g_min, g_cmd * (10.0 ** (-k_int * dt / 20.0)))
        else:
            # Below Tsoft: exponential release on linear gain modulated by cooling below Tsoft
            cool_fac = min(1.0, max(0.0, (tsoft - Tc) / 25.0))
            rate = (0.15 + 0.85 * cool_fac) / tau_rel
            g_cmd = 1.0 - math.exp(-dt * rate) * (1.0 - g_cmd)
        g_lin = (g_cmd + a_att * (g_lin - g_cmd)) if g_cmd < g_lin else g_cmd
        out[i] = 20.0 * math.log10(max(g_lin, 1e-6))
        pw = (p_in_on if ts[i] < on_s else p_in_off) * (g_lin ** 2)
        dt_c = ac * dt_c + (1 - ac) * d["rc"] * pw
        dt_m = am * dt_m + (1 - am) * d["rm"] * pw
    return out


def main():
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
    datasets = []
    for s in specs:
        ts, gdb = capture_10ms(s[1], s[2], s[3], s[4], s[5], s[11])
        datasets.append((*s[:11], ts, gdb))

    def loss(p):
        if p[0] < 0 or p[1] < 0 or p[2] <= 0.1 or p[3] < 0 or p[4] <= 0.5 or p[5] < 0 or p[6] < 0 or p[7] < 0.05:
            return 1e6
        # Measure MAE + RMSE (with light weight on jump-instant jitter)
        tot = 0.0
        for ds in datasets:
            gs = sim_anchored(p, ds); gm = ds[12]
            tot += float(np.mean(np.abs(gs[5:] - gm[5:])))
        return tot / len(datasets)

    x0 = np.array([0.65, 0.05, 2.30, 0.95, 4.605, 1.10, 1.50, 0.50], dtype=np.float64)
    n = len(x0)
    simplex = [x0.copy()]
    for i in range(n):
        v = x0.copy(); v[i] *= 1.2
        simplex.append(v)
    vals = [loss(p) for p in simplex]
    for _ in range(450):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]; vals = [vals[i] for i in order]
        cen = np.mean(simplex[:-1], axis=0)
        xr = cen + (cen - simplex[-1]); fr = loss(xr)
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = cen + 2 * (xr - cen); fe = loss(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = cen + 0.5 * (simplex[-1] - cen); fc = loss(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = loss(simplex[i])

    bp, bmae = simplex[0], vals[0]
    pnames = ["soft_db", "k_int", "jump_db", "c_hr", "tau_div", "tau_floor", "soft_rel_pow", "debounce_s"]
    print(f"=== Physics-Anchored Thermal Fit: Mean MAE = {bmae:.3f} dB ===")
    print("  Params:", {k: round(float(v), 4) for k, v in zip(pnames, bp)})
    per = {}
    for ds in datasets:
        gs = sim_anchored(bp, ds); gm = ds[12]; ts = ds[11]; on_s = ds[4]
        mae_all = float(np.mean(np.abs(gs[5:] - gm[5:])))
        med_all = float(np.median(np.abs(gs[5:] - gm[5:])))
        m_cool = ts > on_s + 0.5
        mae_cool = float(np.mean(np.abs(gs[m_cool] - gm[m_cool])))
        ss_err = abs(float(np.mean(gs[int(on_s*100)-200:int(on_s*100)-5]) - np.mean(gm[int(on_s*100)-200:int(on_s*100)-5])))
        print(f"  {ds[0]:18s}: MAE={mae_all:.3f}dB  MedianErr={med_all:.3f}dB  SS_err={ss_err:.3f}dB  Cool_MAE={mae_cool:.3f}dB")
        per[ds[0]] = {"mae_all": round(mae_all, 4), "median_err": round(med_all, 4), "ss_err": round(ss_err, 4), "cool_mae": round(mae_cool, 4)}

    json.dump({"best_params": {k: round(float(v), 5) for k, v in zip(pnames, bp)},
               "overall_mae_db": round(float(bmae), 4), "per_dataset": per}, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
