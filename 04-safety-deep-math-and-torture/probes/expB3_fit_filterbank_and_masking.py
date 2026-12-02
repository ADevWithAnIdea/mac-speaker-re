#!/usr/bin/env python3
"""Experiment B (Part 3): Exact Frozen-Gain Impulse Kernel (FIR vs STFT) + Exact MaskEnergy Law."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expB3_exact_math.json"
SR = 48000

PID_ENABLE_CL = 1
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587
PID_FB_LATENCY = 1048597

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_VLIM0, LO_VLIM1, LO_VLIM2 = 9, 10, 11
LO_ME0, LO_ME1, LO_ME2, LO_ME3 = 12, 13, 14, 15
LO_BC0, LO_BC1, LO_BC2, LO_BC3, LO_BC4 = 17, 18, 19, 20, 21
LO_MAX_VEL_ATT = 22
LO_BANDWIDTH = 29

TS = {
    "AID37": dict(vfs=11.9, rdc=4.211228, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349),
    "AID44": dict(vfs=7.3,  rdc=4.200,    bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0),
}

def ts_hv(aid, freq_hz):
    p = TS[aid]
    s = 1j * 2.0 * math.pi * freq_hz
    z_m = s * p["mms"] + p["rms"] + p["kms"] / s
    return abs(p["bl"] * p["vfs"] / (p["rdc"] * z_m + p["bl"] ** 2))


def run_lsm(aid, nch, x_in, lsm_params=None):
    with tempfile.TemporaryDirectory(prefix="expB3_") as td:
        in_p = os.path.join(td, "in.f32")
        out_p = os.path.join(td, "out.f32")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-o", out_p, "-q", "off"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return np.fromfile(out_p, dtype=np.float32).reshape(-1, nch)


def base_vel(max_att=11.0, extra=None):
    p = {
        PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 1,
        PID_CTRL_PWR: 0, PID_CTRL_TEMP: 0, PID_COMP_RES: 0,
        ch_pid(0, LO_MAX_VEL_ATT): max_att,
    }
    if extra:
        p.update(extra)
    return p


def frozen_impulse(aid, nch, params, trig_f, trig_a, imp_idx):
    """Gain is saturated at MaxVelocityAttenuation -> 100% frozen linear system!"""
    N = int(1.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    eps = 1e-4
    x0 = np.zeros((N, nch), dtype=np.float32)
    x0[:, 0] = (trig_a * np.sin(2 * np.pi * trig_f * t)).astype(np.float32)
    y0 = run_lsm(aid, nch, x0, params)
    x1 = x0.copy()
    x1[imp_idx, 0] += eps
    y1 = run_lsm(aid, nch, x1, params)
    h = (y1[:, 0].astype(np.float64) - y0[:, 0].astype(np.float64)) / eps
    c = imp_idx + 352
    hw = h[c - 512:c + 512].copy()
    hw[512] -= 1.0  # isolate -(1-g)*h_band[n]
    pk = np.max(np.abs(hw))
    nz = np.where(np.abs(hw) > 1e-5 * pk)[0]
    lo = int(nz[0] - 512) if len(nz) else 0
    hi = int(nz[-1] - 512) if len(nz) else 0
    # Check even symmetry hw[512+k] == hw[512-k]
    m = max(abs(lo), abs(hi))
    seg = hw[512 - m:512 + m + 1]
    sym_err = float(np.max(np.abs(seg - seg[::-1])) / max(pk, 1e-12))
    # Frequency response of -hw
    H = np.fft.rfft(np.roll(-hw, -512))
    freqs = np.fft.rfftfreq(len(hw), 1.0 / SR)
    imag_err = float(np.max(np.abs(np.imag(H))) / max(np.max(np.abs(np.real(H))), 1e-12))
    return hw, lo, hi, sym_err, imag_err, freqs, np.real(H)


def meas_vout(aid, nch, params, f_probe, amp_probe, mask_f=10000.0, mask_amp=0.0):
    N = int(1.4 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, nch), dtype=np.float32)
    sig = amp_probe * np.sin(2 * np.pi * f_probe * t)
    if mask_amp > 0.0:
        sig = sig + mask_amp * np.sin(2 * np.pi * mask_f * t)
    x[:, 0] = sig.astype(np.float32)
    y = run_lsm(aid, nch, x, params)
    n0, lat, W = int(0.5 * SR), 352, int(0.6 * SR)
    w = np.hanning(W); ws = np.sum(w) / 2.0; tw = np.arange(W) / SR
    ao = float(abs(np.sum(y[n0 + lat:n0 + lat + W, 0].astype(np.float64) * w * np.exp(-2j * np.pi * f_probe * tw)) / ws))
    return round(20.0 * math.log10(max(ao, 1e-12) / amp_probe), 4), round(ao * ts_hv(aid, f_probe), 5)


def main():
    res = {"frozen_kernels": {}, "shift_invariance": {}, "exact_mask_law": {}}

    print("=== 1. Frozen-Gain Linearized Impulse Kernels & Shift-Invariance ===")
    # On AID37, 911 Hz @ 0.5 FS needs ~19 dB cut -> with MaxVelAtt=11 dB it is 100% saturated/frozen!
    h_a, lo_a, hi_a, sym_a, im_a, freqs, H_a = frozen_impulse("AID37", 4, base_vel(11.0), 911.0, 0.50, 48000)
    h_b, lo_b, hi_b, sym_b, im_b, _, _ = frozen_impulse("AID37", 4, base_vel(11.0), 911.0, 0.50, 48017)
    h_c, lo_c, hi_c, sym_c, im_c, _, _ = frozen_impulse("AID37", 4, base_vel(11.0), 911.0, 0.50, 48063)
    diff_ab = float(np.max(np.abs(h_a - h_b)) / np.max(np.abs(h_a)))
    diff_ac = float(np.max(np.abs(h_a - h_c)) / np.max(np.abs(h_a)))
    print(f"  AID37 911Hz (fblat=2ms)  idx=48000: taps=[{lo_a:+d}..{hi_a:+d}] (N={hi_a-lo_a+1}) symErr={sym_a:.6f} imagErr={im_a:.6f}")
    print(f"  Shift-invariance diff: (48000 vs 48017)={diff_ab:.6f}, (48000 vs 48063)={diff_ac:.6f}")
    res["shift_invariance"]["AID37_911Hz"] = {
        "lo": lo_a, "hi": hi_a, "taps": hi_a - lo_a + 1, "sym_err": sym_a, "imag_err": im_a,
        "shift_17_err": diff_ab, "shift_63_err": diff_ac,
    }

    # Test FilterbankLatency sweep (1, 2, 3.333, 5 ms) on AID37 and AID44!
    for aid, nch, tf, ta, ma, fblats in [
        ("AID37", 4, 911.0, 0.50, 11.0, [1.0, 2.0, 3.33333, 5.0]),
        ("AID44", 2, 650.0, 0.90, 10.0, [2.0, 3.33333]),
    ]:
        for fbl in fblats:
            h, lo, hi, sym, im, fr, Hr = frozen_impulse(aid, nch, base_vel(ma, {PID_FB_LATENCY: fbl}), tf, ta, 48000)
            # Check exact latency shift if FilterbankLatency changes!
            # Also check how taps relate to fbl * 48 samples!
            key = f"{aid}_fblat_{fbl:.3f}ms"
            print(f"  {key:24s}: taps=[{lo:+4d}..{hi:+4d}] (span={hi-lo+1:3d}, 2*fbl*48+1={int(round(2*fbl*48))+1:3d}) symErr={sym:.6f} imagErr={im:.6f}")
            # Save normalized frequency response at key freqs
            pk = float(np.max(Hr))
            res["frozen_kernels"][key] = {
                "lo": lo, "hi": hi, "span": hi - lo + 1,
                "expected_2fbl_plus_1": int(round(2 * fbl * 48)) + 1,
                "sym_err": round(sym, 6), "imag_err": round(im, 6),
                "peak_atten_lin": round(pk, 5),
                "center_taps_11": [round(float(x), 6) for x in h[512 - 5:512 + 6]],
            }

    # Test Bandwidth = 0, 1, 2 on AID37 (using BandCenter2=600, trig=911Hz vs 521Hz)
    print("\n=== 2. Bandwidth Parameter Sweep (0, 1, 2) on AID37 911Hz ===")
    for bw in [0.0, 0.5, 1.0, 1.5, 2.0]:
        h, lo, hi, sym, im, fr, Hr = frozen_impulse("AID37", 4, base_vel(11.0, {ch_pid(0, LO_BANDWIDTH): bw}), 911.0, 0.50, 48000)
        pk = float(np.max(Hr))
        print(f"  Bandwidth={bw:.1f}: taps=[{lo:+d}..{hi:+d}] pk_lin={pk:.5f} symErr={sym:.6f}")
        res["frozen_kernels"][f"AID37_bw_{bw:.1f}"] = {"lo": lo, "hi": hi, "pk_lin": round(pk, 5)}

    # =========================================================================
    # 3. Exact MaskEnergy0..3 -> VelocityLimit0..2 Mapping Law!
    # =========================================================================
    print("\n=== 3. Exact MaskEnergy0..3 -> VelocityLimit0..2 Mapping (AID44 & AID37) ===")
    # On AID44: set MaskEnergy0..3 = [10, 20, 30, 40], VelocityLimit0..2 = [0.20, 0.40, 0.80]
    # Use a 10 kHz tone at exact dBFS steps so we can read off E_mask(mask_dBFS) to 0.05 dB!
    # Note: at 10 kHz on AID44, v(10kHz) per 1.0 FS = ts_hv("AID44", 10000) = 0.0175 m/s (tiny!)
    print(f"  v(10kHz) at 1.0 FS: AID44={ts_hv('AID44', 10000):.5f} m/s, AID37={ts_hv('AID37', 10000):.5f} m/s")
    for aid, nch, pf, vlims, mes in [
        ("AID44", 2, 522.0, (0.20, 0.40, 0.80), (10.0, 20.0, 30.0, 40.0)),
        ("AID37", 4, 521.0, (0.04, 0.08, 0.16), (10.0, 20.0, 30.0, 40.0)),
    ]:
        prm = base_vel(36.0, {
            ch_pid(0, LO_VLIM0): vlims[0],
            ch_pid(0, LO_VLIM1): vlims[1],
            ch_pid(0, LO_VLIM2): vlims[2],
            ch_pid(0, LO_ME0): mes[0],
            ch_pid(0, LO_ME1): mes[1],
            ch_pid(0, LO_ME2): mes[2],
            ch_pid(0, LO_ME3): mes[3],
        })
        rows = []
        print(f"  --- {aid} Vlim={vlims}, ME={mes} ---")
        for mdb in [-999, -50, -40, -35, -30, -25, -20, -15, -10, -5, -1]:
            ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0))
            gdb, vout = meas_vout(aid, nch, prm, pf, 0.50, mask_f=10000.0, mask_amp=ma)
            v_mask = ma * ts_hv(aid, 10000.0)
            v_tot = vout + v_mask  # peak sum of two sines = |v_probe| + |v_mask|
            rows.append({"mask_db": mdb, "gain_db": gdb, "v_probe": vout, "v_mask": round(v_mask, 5), "v_sum": round(v_tot, 5)})
            print(f"    mask={mdb:4d}dBFS: g={gdb:+7.3f}dB  v_probe={vout:.5f}  v_mask={v_mask:.5f}  v_sum={v_tot:.5f} m/s")
        res["exact_mask_law"][aid] = rows

    # Also test VoltsFullScale dependence of MaskEnergy on AID44 (Vfs = 7.3 vs 14.6 -> +6 dB)
    print("\n=== 4. Does MaskEnergy depend on VoltsFullScale? (AID44 Vfs=7.3 vs 14.6) ===")
    for vfs in [7.3, 14.6]:
        prm = base_vel(36.0, {
            ch_pid(0, 0): vfs,  # VoltsFullScale
            ch_pid(0, LO_VLIM0): 0.20, ch_pid(0, LO_VLIM1): 0.40, ch_pid(0, LO_VLIM2): 0.80,
            ch_pid(0, LO_ME0): 10.0, ch_pid(0, LO_ME1): 20.0, ch_pid(0, LO_ME2): 30.0, ch_pid(0, LO_ME3): 40.0,
        })
        # Adjust v_out scale by vfs/7.3
        gdb, v73 = meas_vout("AID44", 2, prm, 522.0, 0.50, mask_f=10000.0, mask_amp=10**(-20/20))
        v_actual = v73 * (vfs / 7.3)
        print(f"  Vfs={vfs:4.1f}V @ mask=-20dBFS: g={gdb:+7.3f}dB  v_actual={v_actual:.5f} m/s")
        res["exact_mask_law"][f"AID44_vfs_{vfs}"] = {"gain_db": gdb, "v_actual": round(v_actual, 5)}

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
