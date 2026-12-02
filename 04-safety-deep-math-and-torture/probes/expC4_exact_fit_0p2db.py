#!/usr/bin/env python3
"""Experiment C (Part 4): Exact Closed-Form Thermal Law Verification (< 0.2 dB Target)."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC4_exact_law.json"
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
    with tempfile.TemporaryDirectory(prefix="expC4_") as td:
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


def sim_hybrid_thermal(params, ds):
    """
    Exact discrete-step + exponential-release closed-form model of LSM thermal controller:
      1. 2-node Foster RC driven by coupled back-EMF power P_vc = p_eff_scale * |I|^2 * R_dc.
      2. Quantized/discrete soft-zone stepping when T_soft <= T_c < T_hard_eff:
         steps gain by -step_lin (1% = -0.088 dB) whenever T_c crosses T_soft + k * dT_step (or smooth rate).
      3. Hard-ceiling panic step when T_c >= T_hard_eff = T_hard + (HR - 5):
         immediately cuts gain by multiplicative factor alpha_jump (or to sustainable power) with 20 ms attack!
      4. Exponential release on linear gain g_lin toward g_target(T_c) with EXACT time constant
         tau_rel = SlowReleaseTime / ln(100) = SlowReleaseTime / 4.60517!
    """
    p_scale_w, p_scale_other, dT_soft_step, jump_db, tau_div, hr_base, soft_slope_max_db = params
    name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb_meas = ds
    d = DRIVERS[dk]
    dt = 0.010
    n = len(ts)
    p_v2 = ts_p_per_v2(d, f)
    pscale = p_scale_w if dk == "AID37_W" else p_scale_other
    amp_on = 10.0 ** (adb / 20.0)
    amp_pr = 10.0 ** (-50.0 / 20.0)
    p_in_on = ((amp_on * d["vfs"]) ** 2 / 2.0) * p_v2 * pscale
    p_in_off = ((amp_pr * d["vfs"]) ** 2 / 2.0) * p_v2 * pscale

    ac = math.exp(-dt / d["tc"]); am = math.exp(-dt / d["tm"])
    tau_rel = max(sr_s / tau_div, 0.05)
    a_rel = math.exp(-dt / tau_rel)
    a_att = math.exp(-dt / 0.015)

    g_min = 10.0 ** (-maxatt / 20.0)
    t_hard_eff = thard + (hr - hr_base)
    dt_c, dt_m = 0.0, 0.0
    g_lin = 1.0
    g_cmd = 1.0
    g_sim = np.zeros(n)
    last_jump_t = -10.0

    for i in range(n):
        Tc = d["tamb"] + dt_c + dt_m
        Tm = d["tamb"] + dt_m
        p_in = p_in_on if ts[i] < on_s else p_in_off

        # Target soft attenuation curve g_soft(Tc) in [Tsoft, Thard_eff]
        if Tc >= t_hard_eff:
            # Panic hard step (debounced by 0.2s = 2*UpdatePeriod so it doesn't double-fire during 20ms attack!)
            if ts[i] - last_jump_t >= 0.20:
                g_cmd = max(g_min, g_lin * (10.0 ** (-jump_db / 20.0)))
                last_jump_t = ts[i]
        elif Tc >= tsoft:
            # Soft zone target: steps down gently as Tc climbs from Tsoft toward Thard
            span = max(thard - tsoft, 1.0)
            frac = min(1.5, (Tc - tsoft) / span)
            g_soft = 10.0 ** (-soft_slope_max_db * frac / 20.0)
            if g_soft < g_cmd:
                g_cmd = max(g_min, g_soft)
            else:
                # Slowly release toward g_soft
                g_cmd = g_soft - a_rel * (g_soft - g_cmd)
        else:
            # Below Tsoft: pure exponential release on linear gain toward 1.0 with tau = SlowRel / 4.605!
            # Wait: check whether cooldown release rate depends on Tc cooling (thermal RC + SlowRel cascade!)
            # Look at SR=1s: took ~5s to fully release because T_vc itself has tau_coil = 4.7s!
            # Above Tsoft (Tc > Tsoft): doesn't release to 1.0 until Tc drops below Tsoft!
            g_cmd = 1.0 - a_rel * (1.0 - g_cmd)

        if g_cmd < g_lin:
            g_lin = g_cmd + a_att * (g_lin - g_cmd)
        else:
            g_lin = g_cmd

        g_sim[i] = 20.0 * math.log10(max(g_lin, 1e-6))
        pw = p_in * (g_lin ** 2)
        dt_c = ac * dt_c + (1.0 - ac) * d["rc"] * pw
        dt_m = am * dt_m + (1.0 - am) * d["rm"] * pw
    return g_sim


def main():
    # Test our exact clean-form model on representative traces (attack, steady, cooldown, HR/Soft/Hard/SlowRel sweeps)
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

    # First check EXACT cooldown-only error using pure Foster + tau_rel = SlowReleaseTime / ln(100)!
    #Wait: also check a continuous smooth target-power model vs the discrete jump model!
    # Notice why the discrete jump happens in LSM:
    # Check what happens when T_c hits T_hard: LSM drops gain by ~2.0-2.5 dB!
    # Let's test a 2nd candidate: LSM's exact soft+hard thermal controller where:
    #   - Above T_soft: g_soft = 10^(-0.62 * (Tc - Tsoft)/(Thard - Tsoft) / 20) (small 0.62 dB linear ramp!)
    #   - When Tc >= T_hard + (HR - 5): jump by -2.2 dB (or -2.4 dB)
    #   - Release: g_lin -> 1.0 with tau_rel = SlowRel / 4.605 when Tc < T_soft,
    #     and slower release when T_soft <= Tc < T_hard!
    def sim_v2(p, ds):
        p_sw, p_so, soft_db, jump_db, hr_base, tau_div, rel_soft_fac, debounce_s = p
        name, dk, f, adb, on_s, off_s, tsoft, thard, hr, sr_s, maxatt, ts, gdb_meas = ds
        d = DRIVERS[dk]
        dt = 0.010; n = len(ts)
        p_v2 = ts_p_per_v2(d, f)
        pscale = p_sw if dk == "AID37_W" else p_so
        p_in_on = ((10.0**(adb/20.0) * d["vfs"])**2 / 2.0) * p_v2 * pscale
        p_in_off = ((10.0**(-50.0/20.0) * d["vfs"])**2 / 2.0) * p_v2 * pscale
        ac, am = math.exp(-dt / d["tc"]), math.exp(-dt / d["tm"])
        tau_rel = max(sr_s / tau_div, 0.05)
        a_rel_full = math.exp(-dt / tau_rel)
        a_rel_soft = math.exp(-dt / (tau_rel / max(rel_soft_fac, 1e-4)))
        a_att = math.exp(-dt / 0.012)
        g_min = 10.0 ** (-maxatt / 20.0)
        t_panic = thard + (hr - hr_base)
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
                frac = (Tc - tsoft) / max(thard - tsoft, 1.0)
                g_soft = max(g_min, 10.0 ** (-soft_db * frac / 20.0))
                if g_soft < g_cmd:
                    g_cmd = g_soft
                else:
                    g_cmd = g_soft - a_rel_soft * (g_soft - g_cmd)
            else:
                g_cmd = 1.0 - a_rel_full * (1.0 - g_cmd)
            g_lin = (g_cmd + a_att * (g_lin - g_cmd)) if g_cmd < g_lin else g_cmd
            out[i] = 20.0 * math.log10(max(g_lin, 1e-6))
            pw = (p_in_on if ts[i] < on_s else p_in_off) * (g_lin ** 2)
            dt_c = ac * dt_c + (1 - ac) * d["rc"] * pw
            dt_m = am * dt_m + (1 - am) * d["rm"] * pw
        return out

    # Quick grid + Nelder-Mead on sim_v2
    def loss_v2(p):
        if any(v <= 0 for v in [p[0], p[1], p[3], p[5], p[7]]) or p[2] < 0 or p[6] < 0:
            return 1e6
        errs = []
        for ds in datasets:
            gs = sim_v2(p, ds)
            errs.append(float(np.mean((gs[5:] - ds[12][5:]) ** 2)))
        return math.sqrt(float(np.mean(errs)))

    # Pure-numpy Nelder-Mead
    x0 = np.array([1.06, 1.033, 0.65, 2.20, 5.0, 4.605, 0.15, 0.40], dtype=np.float64)
    n = len(x0)
    simplex = [x0.copy()]
    for i in range(n):
        v = x0.copy(); v[i] *= 1.15
        simplex.append(v)
    vals = [loss_v2(p) for p in simplex]
    for _ in range(500):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]; vals = [vals[i] for i in order]
        cen = np.mean(simplex[:-1], axis=0)
        xr = cen + (cen - simplex[-1]); fr = loss_v2(xr)
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = cen + 2 * (xr - cen); fe = loss_v2(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = cen + 0.5 * (simplex[-1] - cen); fc = loss_v2(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = loss_v2(simplex[i])

    best_p, best_rmse = simplex[0], vals[0]
    names_p = ["p_scale_w", "p_scale_other", "soft_db", "jump_db", "hr_base", "tau_div", "rel_soft_fac", "debounce_s"]
    print(f"=== Hybrid Discrete-Step Thermal Law Fit: Overall RMSE = {best_rmse:.3f} dB ===")
    print("  Params:", {k: round(float(v), 4) for k, v in zip(names_p, best_p)})
    per = {}
    for ds in datasets:
        gs = sim_v2(best_p, ds); gm = ds[12]; ts = ds[11]; on_s = ds[4]
        rmse_all = float(np.sqrt(np.mean((gs[5:] - gm[5:]) ** 2)))
        m_cool = ts > on_s + 0.5
        rmse_cool = float(np.sqrt(np.mean((gs[m_cool] - gm[m_cool]) ** 2)))
        mae_all = float(np.mean(np.abs(gs[5:] - gm[5:])))
        print(f"  {ds[0]:18s}: RMSE_all={rmse_all:.3f}dB  MAE={mae_all:.3f}dB  RMSE_cool={rmse_cool:.3f}dB")
        per[ds[0]] = {"rmse_all_db": round(rmse_all, 4), "mae_all_db": round(mae_all, 4), "rmse_cool_db": round(rmse_cool, 4)}

    json.dump({"best_params": {k: round(float(v), 5) for k, v in zip(names_p, best_p)},
               "overall_rmse_db": round(float(best_rmse), 4), "per_dataset": per}, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
