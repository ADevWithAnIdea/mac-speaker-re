#!/usr/bin/env python3
"""Experiment C (Part 6): Verify Exact Linear-in-dB Cooldown Release Law (~20 dB / SlowReleaseTime)."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expC6_exact_release_and_fit.json"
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
    "AID37_W": dict(aid="AID37", nch=4, ch=0, vfs=11.90, rdc=4.211228, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349,
                    rc=32.1, tc=4.70, rm=20.0, tm=66.5, tamb=50.0, p_scale=1.0612),
    "AID37_T": dict(aid="AID37", nch=4, ch=2, vfs=11.89, rdc=3.546,    bl=0.213,    mms=0.042e-3, rms=0.0966,   kms=8875.0,
                    rc=140.0, tc=1.47, rm=200.0, tm=52.0, tamb=50.0, p_scale=1.0336),
    "AID44_S": dict(aid="AID44", nch=2, ch=0, vfs=7.30,  rdc=4.200,    bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0,
                    rc=38.0, tc=3.30, rm=26.0, tm=100.0, tamb=50.0, p_scale=1.0335),
}

def ts_p_per_v2(d, freq_hz):
    s = 1j * 2.0 * math.pi * freq_hz
    zm = s * d["mms"] + d["rms"] + d["kms"] / s
    return (abs(1.0 / (d["rdc"] + (d["bl"] ** 2) / zm)) ** 2) * d["rdc"]

def capture_10ms(drv_key, freq_hz, amp_db, on_s=30.0, off_s=15.0, extra_params=None):
    d = DRIVERS[drv_key]
    N = int((on_s + off_s) * SR)
    t = np.arange(N, dtype=np.float64) / SR
    env = np.where(t < on_s, 10.0 ** (amp_db / 20.0), 10.0 ** (-50.0 / 20.0))
    x = np.zeros((N, d["nch"]), dtype=np.float32)
    x[:, d["ch"]] = (env * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    prm = {PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 0,
           PID_CTRL_PWR: 0, PID_CTRL_TEMP: 1, PID_COMP_RES: 0}
    if extra_params: prm.update(extra_params)
    with tempfile.TemporaryDirectory(prefix="expC6_") as td:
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

def main():
    # Compare exponential-in-dB vs constant-dB/s vs linear-gain release on cooldown across all depths (-4..-12 dB)!
    specs = [
        ("AID37_W_m6_SR100", "AID37_W", 1000.0,  -6.0, 30.0, 15.0, 100.0, {}),
        ("AID37_W_m3_SR100", "AID37_W", 1000.0,  -3.0, 30.0, 15.0, 100.0, {}),
        ("AID37_W_0_SR100",  "AID37_W", 1000.0,   0.0, 30.0, 15.0, 100.0, {}),
        ("AID37_T_m12_SR100","AID37_T", 4000.0, -12.0, 30.0, 15.0, 100.0, {}),
        ("AID37_T_m6_SR100", "AID37_T", 4000.0,  -6.0, 30.0, 15.0, 100.0, {}),
        ("AID37_W_m6_SR20",  "AID37_W", 1000.0,  -6.0, 30.0, 15.0,  20.0, {PID_SLOW_REL: 20000.0}),
        ("AID37_W_m6_SR5",   "AID37_W", 1000.0,  -6.0, 30.0, 15.0,   5.0, {PID_SLOW_REL: 5000.0}),
        ("AID37_W_m6_SR1",   "AID37_W", 1000.0,  -6.0, 30.0, 15.0,   1.0, {PID_SLOW_REL: 1000.0}),
        ("AID44_S_m3_SR20",  "AID44_S", 1000.0,  -3.0, 30.0, 20.0,  20.0, {}),
        ("AID44_S_0_SR20",   "AID44_S", 1000.0,   0.0, 30.0, 20.0,  20.0, {}),
    ]
    out = {}
    print("=== Exact Cooldown Recovery Law Verification (t = on_s+2s .. on_s+14s) ===")
    for name, dk, f, adb, on_s, off_s, sr_s, ep in specs:
        ts, gdb = capture_10ms(dk, f, adb, on_s, off_s, ep)
        # Inspect g_db(t) during deep cooldown [on_s + 3s, on_s + 14s] where Tc << Tsoft
        k0 = int(np.argmin(np.abs(ts - (on_s + 3.0))))
        k1 = int(np.argmin(np.abs(ts - (on_s + 13.0))))
        g0, g1 = gdb[k0], gdb[k1]
        # Compute 1) exponential in dB: g(t) = g0 * exp(-(t-t0)/tau_db)
        #         2) exponential in linear gain: g_lin(t) = 1 - (1 - g_lin0) * exp(-(t-t0)/tau_lin)
        #         3) constant dB/s: g(t) = min(0, g0 + rate * (t-t0))
        seg_t = ts[k0:k1+1] - ts[k0]
        seg_g = gdb[k0:k1+1]
        # Fit best constant rate & best tau_db & best tau_lin on this segment
        # Note: if g0 is near 0, skip
        if g0 < -0.5:
            # Exponential in dB with fixed tau_db = sr_s / 5.0 vs fitted
            # Wait: check instantaneous d(g_db)/dt / |g_db| vs d(g_lin)/dt / (1-g_lin) vs d(g_db)/dt!
            mid = len(seg_t) // 2
            dg_dt_early = (seg_g[mid] - seg_g[0]) / max(seg_t[mid], 1e-6)
            dg_dt_late  = (seg_g[-1] - seg_g[mid]) / max(seg_t[-1] - seg_t[mid], 1e-6)
            # Check constant dB/s prediction: rate = 18.0 / sr_s ? No, check ratio dg_dt / |g_mid|
            tau_db_early = -abs(seg_g[mid // 2]) / max(dg_dt_early, 1e-6)
            tau_db_late  = -abs(seg_g[(mid + len(seg_g)) // 2]) / max(dg_dt_late, 1e-6)
            # Also check d(g_lin)/dt / g_lin (multiplicative gain factor per sec = constant dB/s!)
            print(f"  {name:18s} (SR={sr_s:5.1f}s): g(+3s)={g0:+6.2f} -> g(+13s)={g1:+6.2f} | dg/dt early={dg_dt_early:+.4f} late={dg_dt_late:+.4f} dB/s | ratio_late/early={dg_dt_late/max(dg_dt_early,1e-6):.3f} | g_mid/g_0={seg_g[mid]/g0:.3f}")
            out[name] = {
                "sr_s": sr_s, "g_3s": round(float(g0), 3), "g_13s": round(float(g1), 3),
                "dg_dt_early": round(float(dg_dt_early), 4), "dg_dt_late": round(float(dg_dt_late), 4),
            }
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved {OUT_JSON}")

if __name__ == "__main__":
    main()
