#!/usr/bin/env python3
"""Experiment B (Part 2): Exact Linear-Phase FIR Basis Kernel + Cross-Channel Masking Law."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expB2_basis_and_masking.json"
SR = 48000

PID_ENABLE_CL = 1
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587
PID_USE_FAST_PK = 1048590
PID_FB_LATENCY = 1048597

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_VLIM0 = 9
LO_VLIM1 = 10
LO_VLIM2 = 11
LO_ME0 = 12
LO_ME1 = 13
LO_ME2 = 14
LO_ME3 = 15
LO_BC0 = 17
LO_BC1 = 18
LO_BC2 = 19
LO_BC3 = 20
LO_BC4 = 21
LO_MAX_VEL_ATT = 22
LO_VEL_IGN_LO = 23
LO_VEL_IGN_HI = 24
LO_BANDWIDTH = 29

TS = {
    "AID37": dict(vfs=11.9, rdc=4.211228, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349),
    "AID44": dict(vfs=7.3,  rdc=4.200,    bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0),
}

def ts_hv(aid, freq_hz):
    p = TS[aid]
    w = 2.0 * math.pi * freq_hz
    s = 1j * w
    z_m = s * p["mms"] + p["rms"] + p["kms"] / s
    return abs(p["bl"] * p["vfs"] / (p["rdc"] * z_m + p["bl"] ** 2))


def run_lsm(aid, nch, x_in, lsm_params=None):
    with tempfile.TemporaryDirectory(prefix="expB2_") as td:
        in_p = os.path.join(td, "in.f32")
        out_p = os.path.join(td, "out.f32")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-o", out_p, "-q", "off"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return np.fromfile(out_p, dtype=np.float32).reshape(-1, nch)


def base_isolate(ctrl_disp=0, ctrl_vel=0, ctrl_peak=0):
    return {
        PID_ENABLE_CL: 0,
        PID_CTRL_PEAK: ctrl_peak,
        PID_CTRL_DISP: ctrl_disp,
        PID_CTRL_VEL: ctrl_vel,
        PID_CTRL_PWR: 0,
        PID_CTRL_TEMP: 0,
        PID_COMP_RES: 0,
    }


def extract_band_impulse_and_tf(aid, nch, params, trig_freq, trig_amp, probe_ch=0):
    """
    Inject a steady trigger tone + a tiny isolated single-sample impulse (delta = 1e-4)
    in steady state (t=1.0s)! Subtract the steady trigger-only output to get the EXACT
    linearized impulse response h_ind[n] of the active filterbank cut directly in time domain!
    """
    N = int(1.6 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    imp_idx = int(1.0 * SR)
    imp_amp = 2e-4

    x0 = np.zeros((N, nch), dtype=np.float32)
    x0[:, probe_ch] = (trig_amp * np.sin(2 * np.pi * trig_freq * t)).astype(np.float32)
    y0 = run_lsm(aid, nch, x0, params)

    x1 = x0.copy()
    x1[imp_idx, probe_ch] += imp_amp
    y1 = run_lsm(aid, nch, x1, params)

    # Linearized impulse response around latency=352
    h_full = (y1[:, probe_ch].astype(np.float64) - y0[:, probe_ch].astype(np.float64)) / imp_amp
    # Window centered at imp_idx + 352, +/- 512 samples
    center = imp_idx + 352
    hw = h_full[center - 512:center + 512]
    # Measure support (where |h[n]| > 1e-5 relative to delta at center)
    # Note: h_ind = delta[n] - (1 - g) * h_band[n] -> subtract delta[512] to isolate -(1-g)*h_band[n]!
    diff_h = hw.copy()
    diff_h[512] -= 1.0
    nz = np.where(np.abs(diff_h) > 1e-4 * np.max(np.abs(diff_h)))[0]
    if len(nz) > 0:
        first_off = int(nz[0] - 512)
        last_off = int(nz[-1] - 512)
        sym_err = float(np.max(np.abs(diff_h[512 + first_off:512 + last_off + 1] - diff_h[512 + first_off:512 + last_off + 1][::-1])) / np.max(np.abs(diff_h))) if first_off == -last_off else -1.0
    else:
        first_off, last_off, sym_err = 0, 0, -1.0

    # FFT of diff_h (centered at 512) gives -(1-g)*H_band(f)
    H = np.fft.rfft(np.roll(diff_h, -512))
    freqs = np.fft.rfftfreq(len(diff_h), 1.0 / SR)
    # Normalize by peak negative real part to get H_band(f) in [0, 1]
    peak_val = float(np.max(-np.real(H)))
    H_norm = (-np.real(H)) / peak_val if peak_val > 1e-6 else np.zeros_like(freqs)
    imag_max = float(np.max(np.abs(np.imag(H))) / max(peak_val, 1e-9))

    # Find -3 dB (0.707) and -6 dB (0.500) crossing frequencies of H_norm
    above_half = np.where(H_norm >= 0.5)[0]
    f_lo_50 = float(freqs[above_half[0]]) if len(above_half) else 0.0
    f_hi_50 = float(freqs[above_half[-1]]) if len(above_half) else 0.0
    f_peak = float(freqs[int(np.argmax(H_norm))]) if peak_val > 1e-6 else 0.0

    return {
        "trig_freq": trig_freq,
        "first_tap_off": first_off,
        "last_tap_off": last_off,
        "tap_span": last_off - first_off + 1,
        "symmetry_err": round(sym_err, 6),
        "max_imag_ratio": round(imag_max, 6),
        "peak_gain_reduction_lin": round(peak_val, 5),
        "peak_cut_db": round(20.0 * math.log10(max(1.0 - peak_val, 1e-6)), 3),
        "f_peak_hz": round(f_peak, 1),
        "f_lo_50pct_hz": round(f_lo_50, 1),
        "f_hi_50pct_hz": round(f_hi_50, 1),
        "kernel_sample_center": [round(float(x), 6) for x in diff_h[512 - 8:512 + 9]],
    }


def meas_vout(aid, nch, params, f_probe, amp_probe, mask_ch=None, mask_f=10000.0, mask_amp=0.0):
    N = int(1.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, nch), dtype=np.float32)
    x[:, 0] = (amp_probe * np.sin(2 * np.pi * f_probe * t)).astype(np.float32)
    if mask_amp > 0.0 and mask_ch is not None:
        x[:, mask_ch] += (mask_amp * np.sin(2 * np.pi * mask_f * t)).astype(np.float32)
    y = run_lsm(aid, nch, x, params)
    n0, lat, W = int(0.6 * SR), 352, int(0.6 * SR)
    w = np.hanning(W); ws = np.sum(w) / 2.0; tw = np.arange(W) / SR
    ao = float(abs(np.sum(y[n0 + lat:n0 + lat + W, 0].astype(np.float64) * w * np.exp(-2j * np.pi * f_probe * tw)) / ws))
    ai = amp_probe
    gdb = 20.0 * math.log10(max(ao, 1e-12) / ai)
    return round(gdb, 4), round(ao * ts_hv(aid, f_probe), 5)


def main():
    res = {"impulse_kernels": {}, "tweeter_masking_aid37": {}, "masking_aid44": {}}

    print("=== 1. Direct Linearized Impulse Response of Filterbank Bands ===")
    # Trigger each band separately on AID37 (BandCenters = 160, 400, 600, 900, 2000) and AID44 (62, 293, 650, 1634, 4953)
    cases = [
        ("AID37_Band0_Peak_120Hz", "AID37", 4, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 120.0, 1.8),
        ("AID37_Band1_Vel_400Hz", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 400.0, 0.5),
        ("AID37_Band2_Vel_580Hz", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 580.0, 0.5),
        ("AID37_Band3_Vel_950Hz", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 950.0, 0.5),
        ("AID37_Band4_Peak_4kHz", "AID37", 4, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 4000.0, 1.8),
        ("AID44_Band0_Disp_60Hz", "AID44", 2, base_isolate(ctrl_disp=1), 60.0, 0.95),
        ("AID44_Band1_Disp_280Hz", "AID44", 2, base_isolate(ctrl_disp=1), 280.0, 0.95),
        ("AID44_Band2_Vel_650Hz", "AID44", 2, base_isolate(ctrl_vel=1), 650.0, 0.5),
        ("AID44_Band3_Peak_1634Hz", "AID44", 2, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 1634.0, 1.8),
        ("AID44_Band4_Peak_6kHz", "AID44", 2, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 6000.0, 1.8),
    ]
    for name, aid, nch, prm, f, a in cases:
        k = extract_band_impulse_and_tf(aid, nch, prm, f, a)
        res["impulse_kernels"][name] = k
        print(f"  {name:26s}: taps=[{k['first_tap_off']:+4d}..{k['last_tap_off']:+4d}] (span={k['tap_span']:3d}) symErr={k['symmetry_err']:.5f} imag={k['max_imag_ratio']:.5f} cut={k['peak_cut_db']:+6.2f}dB  -6dB=[{k['f_lo_50pct_hz']:.0f}..{k['f_hi_50pct_hz']:.0f}]Hz (pk={k['f_peak_hz']:.0f}Hz)")

    print("\n=== 2. AID37 Cross-Channel Tweeter (ch2) -> Woofer (ch0) Masking Law! ===")
    # Note: AID37 ch0 & ch2 both have SystemNumber = 0!
    # MaskEnergy0..3 = [22.014, 32.928, 41.977, 64.284]; VelocityLimit0..2 = [0.04558, 0.09709, 0.20313]
    prm37 = {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 36.0}
    scan37 = []
    for mdb in [-999, -70, -60, -54, -48, -42, -36, -30, -24, -18, -12, -6, 0]:
        ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0))
        if ma > 0.99: ma = 0.99
        gdb, vout = meas_vout("AID37", 4, prm37, 521.0, 0.50, mask_ch=2, mask_f=10000.0, mask_amp=ma)
        scan37.append({"masker_ch2_db": mdb, "gain_db": gdb, "v_out_ms": vout})
        print(f"  ch2 10kHz={mdb:4d} dBFS -> ch0 521Hz: gain={gdb:+7.3f} dB  v_out={vout:.5f} m/s")
    res["tweeter_masking_aid37"]["ch2_10kHz_level_scan"] = scan37

    # Also test ch3 (right tweeter, SystemNumber=1) masking ch0 (left woofer, SystemNumber=0)!
    gdb_ch3, vout_ch3 = meas_vout("AID37", 4, prm37, 521.0, 0.50, mask_ch=3, mask_f=10000.0, mask_amp=0.50)
    print(f"  ch3 (SystemNumber=1) 10kHz=-6dBFS -> ch0 (SystemNumber=0): gain={gdb_ch3:+.3f} dB  v_out={vout_ch3:.5f} m/s")
    res["tweeter_masking_aid37"]["ch3_cross_system_m6dB"] = {"gain_db": gdb_ch3, "v_out_ms": vout_ch3}

    # Test VelocityLimit0, 1, 2 perturbations under ch2=-6dBFS and ch2=-24dBFS and ch2=0dBFS!
    print("  --- AID37 VelocityLimit0/1/2 ablation under ch2 10kHz masker ---")
    vl_mask37 = {}
    for mdb in [-999, -42, -30, -24, -18, -12, -6, 0]:
        ma = 0.0 if mdb < -100 else min(10.0 ** (mdb / 20.0), 0.99)
        row = {}
        for lbl, extra in [
            ("base", {}),
            ("vlim0_0p06", {ch_pid(0, LO_VLIM0): 0.06}),
            ("vlim1_0p15", {ch_pid(0, LO_VLIM1): 0.15}),
            ("vlim2_0p30", {ch_pid(0, LO_VLIM2): 0.30}),
        ]:
            _, v = meas_vout("AID37", 4, {**prm37, **extra}, 521.0, 0.50, mask_ch=2, mask_f=10000.0, mask_amp=ma)
            row[lbl] = v
        vl_mask37[f"m{mdb}dB"] = row
        print(f"    ch2={mdb:4d}dB: base={row['base']:.4f}  v0=0.06->{row['vlim0_0p06']:.4f}  v1=0.15->{row['vlim1_0p15']:.4f}  v2=0.30->{row['vlim2_0p30']:.4f}")
    res["tweeter_masking_aid37"]["vlim_ablation_vs_ch2"] = vl_mask37

    # Also test Masker freq scan on ch2 (-18 dBFS) to confirm MaskBandMin/Max = 6988..12964 Hz!
    print("  --- AID37 ch2 masker freq scan (-18 dBFS, MaskBand=6988..12964 Hz) ---")
    mf37 = []
    for mf in [2000, 4000, 6000, 6500, 7000, 8000, 10000, 12000, 13000, 14000, 16000]:
        _, v = meas_vout("AID37", 4, prm37, 521.0, 0.50, mask_ch=2, mask_f=float(mf), mask_amp=0.1259)
        mf37.append({"f_hz": mf, "v_out_ms": v})
    print("   ", " ".join(f"{r['f_hz']//1000 if r['f_hz']%1000==0 else r['f_hz']/1000}k:{r['v_out_ms']:.4f}" for r in mf37))
    res["tweeter_masking_aid37"]["ch2_freq_scan_m18dB"] = mf37

    # Check AID44 MaskEnergy0..3 scaling! (Notice AID44 MaskEnergy = [17.48, 29.88, 42.09, 45.03], VelocityLimit = [0.600, 0.702, 1.097])
    print("\n=== 3. AID44 MaskEnergy0..3 & VelocityLimit0..2 Verification ===")
    prm44 = {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 36.0}
    # Use a low-mass 10 kHz masker + 650 Hz probe with MaskEnergy shifted down so it triggers at low masker amp (negligible velocity)
    # Wait: test default AID44 with 10 kHz masker at -30..-3 dBFS AND with MaskEnergy shifted by -30 dB!
    scan44 = []
    for me_shift in [0.0, -30.0]:
        p44 = dict(prm44)
        if me_shift != 0.0:
            p44[ch_pid(0, LO_ME0)] = max(0.0, 17.48 + me_shift)
            p44[ch_pid(0, LO_ME1)] = max(0.0, 29.88 + me_shift)
            p44[ch_pid(0, LO_ME2)] = max(0.0, 42.09 + me_shift)
            p44[ch_pid(0, LO_ME3)] = max(0.0, 45.03 + me_shift)
        sub = []
        for mdb in [-999, -48, -36, -24, -18, -12, -6]:
            ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0))
            gdb, v = meas_vout("AID44", 2, p44, 650.0, 0.50, mask_ch=0, mask_f=10000.0, mask_amp=ma)
            sub.append({"mask_db": mdb, "gain_db": gdb, "v_out_ms": v})
        res["masking_aid44"][f"me_shift_{int(me_shift)}"] = sub
        print(f"  AID44 ME_shift={me_shift:+.0f}: " + " ".join(f"{r['mask_db']}dB:{r['v_out_ms']:.4f}" for r in sub))

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
