#!/usr/bin/env python3
"""Experiment B: Multiband Mechanical Filterbank Topology, VelocityLimit0..2, Masking & Precedence."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expB_multiband_velocity.json"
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
PID_BYPASS_SPTS_B18 = 18446
PID_BYPASS_SPTS_B19 = 19470

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_MASK_MIN = 5
LO_MASK_MAX = 6
LO_VLIM0 = 9
LO_VLIM1 = 10
LO_VLIM2 = 11
LO_ME0 = 12
LO_ME1 = 13
LO_ME2 = 14
LO_ME3 = 15
LO_AMP_LIM = 16
LO_BC0 = 17
LO_BC1 = 18
LO_BC2 = 19
LO_BC3 = 20
LO_BC4 = 21
LO_MAX_VEL_ATT = 22
LO_VEL_IGN_LO = 23
LO_VEL_IGN_HI = 24
LO_MAX_TEMP_ATT = 25
LO_BANDWIDTH = 29

# Driver TS constants (exact from LSM presets)
TS = {
    "AID37": dict(vfs=11.9, rdc=4.211228, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349, xmax=0.400e-3),
    "AID44": dict(vfs=7.3,  rdc=4.200,    bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0,   xmax=0.565e-3),
}

def ts_hv(aid, freq_hz):
    """Exact linear Thiele-Small transfer function V_fs -> peak cone velocity (m/s per FS peak)."""
    p = TS[aid]
    w = 2.0 * math.pi * freq_hz
    s = 1j * w
    # Z_mech(s) = s*Mms + Rms + Kms/s
    # I(s) = V(s) / (Rdc + Bl^2 / Z_mech(s))
    # v(s) = Bl * I(s) / Z_mech(s) = Bl * V(s) / (Rdc * Z_mech(s) + Bl^2)
    z_m = s * p["mms"] + p["rms"] + p["kms"] / s
    hv = p["bl"] * p["vfs"] / (p["rdc"] * z_m + p["bl"] ** 2)
    return abs(hv)

def ts_hx(aid, freq_hz):
    return ts_hv(aid, freq_hz) / (2.0 * math.pi * freq_hz)


def run_lsm(aid, nch, x_in, lsm_params=None, vi_in=None, relay_each=False):
    with tempfile.TemporaryDirectory(prefix="expB_") as td:
        in_p = os.path.join(td, "in.f32")
        out_p = os.path.join(td, "out.f32")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-o", out_p, "-q", "off"]
        if vi_in is not None:
            vi_p = os.path.join(td, "vi.f32")
            np.asarray(vi_in, dtype=np.float32).tofile(vi_p)
            cmd += ["-Y", "-t", vi_p]
            if relay_each:
                cmd += ["-E"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return np.fromfile(out_p, dtype=np.float32).reshape(-1, nch)


def base_isolate(ctrl_temp=0, ctrl_disp=0, ctrl_vel=0, ctrl_peak=0, ctrl_pwr=0, comp_res=0, enable_cl=0):
    return {
        PID_ENABLE_CL: enable_cl,
        PID_CTRL_PEAK: ctrl_peak,
        PID_CTRL_DISP: ctrl_disp,
        PID_CTRL_VEL: ctrl_vel,
        PID_CTRL_PWR: ctrl_pwr,
        PID_CTRL_TEMP: ctrl_temp,
        PID_COMP_RES: comp_res,
    }


def make_comb_freqs():
    # 1/6-octave grid from 40 Hz to 16000 Hz, rounded to distinct integer Hz (1s FFT window -> bin=Hz!)
    raw = [int(round(40.0 * (2.0 ** (k / 6.0)))) for k in range(53)]
    freqs = sorted(set(f for f in raw if 40 <= f <= 16500))
    return freqs


def probe_filterbank(aid, nch, params, trig_freq, trig_amp, comb_freqs, comb_amp=1e-3, dur_s=1.8):
    """Measure exact complex induced transfer function H(f) = Y_trig+comb / Y_ref at comb_freqs."""
    N = int(dur_s * SR)
    t = np.arange(N, dtype=np.float64) / SR
    # Deterministic pseudo-random phases for low crest factor comb
    rng = np.random.default_rng(12345)
    phases = rng.uniform(0, 2 * np.pi, len(comb_freqs))
    comb = np.zeros(N, dtype=np.float64)
    for f, ph in zip(comb_freqs, phases):
        comb += comb_amp * np.sin(2 * np.pi * f * t + ph)

    # Reference run (comb only)
    xref = np.zeros((N, nch), dtype=np.float32)
    xref[:, 0] = comb.astype(np.float32)
    yref = run_lsm(aid, nch, xref, params)

    # Trigger + comb run (ensure trig_freq doesn't collide with any comb freq)
    xtr = np.zeros((N, nch), dtype=np.float32)
    sig_trig = trig_amp * np.sin(2 * np.pi * trig_freq * t)
    xtr[:, 0] = (sig_trig + comb).astype(np.float32)
    ytr = run_lsm(aid, nch, xtr, params)

    # Exact 1.0s (48000-sample) steady-state FFT window starting at t=0.6s (aligned by 352-sample latency)
    n0 = int(0.6 * SR)
    lat = 352
    W = SR  # 1.0s exact -> 1 Hz bin spacing!
    Yr = np.fft.rfft(yref[n0 + lat:n0 + lat + W, 0].astype(np.float64))
    Yt = np.fft.rfft(ytr[n0 + lat:n0 + lat + W, 0].astype(np.float64))
    Xi = np.fft.rfft(xref[n0:n0 + W, 0].astype(np.float64))

    # Reference latency/flatness check
    ref_mag_err = []
    ref_ph_err = []
    tf = []
    for f in comb_freqs:
        if abs(f - trig_freq) < 3 or any(abs(f - m * trig_freq) < 2 for m in (2, 3, 4, 5)):
            continue
        hr = Yr[f] / Xi[f]
        ref_mag_err.append(20.0 * math.log10(max(abs(hr), 1e-12)))
        ref_ph_err.append(math.degrees(np.angle(hr)))
        hi = Yt[f] / Yr[f]
        mag_db = 20.0 * math.log10(max(abs(hi), 1e-12))
        ph_deg = math.degrees(np.angle(hi))
        tf.append({"f_hz": f, "mag_db": round(mag_db, 4), "phase_deg": round(ph_deg, 3)})

    # Trigger cut itself
    Xtr_f = np.fft.rfft(xtr[n0:n0 + W, 0].astype(np.float64))
    trig_bin = int(round(trig_freq))
    trig_hi = Yt[trig_bin] / Xtr_f[trig_bin]
    trig_cut_db = 20.0 * math.log10(max(abs(trig_hi), 1e-12))
    trig_ph_deg = math.degrees(np.angle(trig_hi))
    return {
        "trig_freq": trig_freq,
        "trig_amp": trig_amp,
        "trig_cut_db": round(trig_cut_db, 4),
        "trig_phase_deg": round(trig_ph_deg, 3),
        "ref_max_mag_err_db": round(max(abs(x) for x in ref_mag_err), 4),
        "ref_max_phase_err_deg": round(max(abs(x) for x in ref_ph_err), 3),
        "tf": tf,
    }


def single_tone_meas(aid, nch, params, freq_hz, amp, dur_s=1.4, extra_tone=None):
    N = int(dur_s * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, nch), dtype=np.float32)
    sig = amp * np.sin(2 * np.pi * freq_hz * t)
    if extra_tone is not None:
        ef, ea = extra_tone
        sig = sig + ea * np.sin(2 * np.pi * ef * t)
    x[:, 0] = sig.astype(np.float32)
    y = run_lsm(aid, nch, x, params)
    n0 = int(0.5 * SR)
    lat = 352
    W = int(0.6 * SR)
    w = np.hanning(W)
    ws = np.sum(w) / 2.0
    tw = np.arange(W) / SR
    def amp_at(s, f):
        return float(abs(np.sum(s * w * np.exp(-2j * np.pi * f * tw)) / ws))
    ai = amp_at(x[n0:n0 + W, 0].astype(np.float64), freq_hz)
    ao = amp_at(y[n0 + lat:n0 + lat + W, 0].astype(np.float64), freq_hz)
    gdb = 20.0 * math.log10(max(ao, 1e-12) / max(ai, 1e-12))
    v_out = ao * ts_hv(aid, freq_hz)
    x_out = ao * ts_hx(aid, freq_hz)
    return {"in_amp": ai, "out_amp": ao, "gain_db": round(gdb, 4), "v_out_ms": round(v_out, 5), "x_out_mm": round(x_out * 1e3, 5)}


def main():
    res = {"B1_filterbank_topology": {}, "B2_velocity_limits_and_masking": {}, "B3_precedence_interaction": {}}
    comb_freqs = make_comb_freqs()
    print(f"Comb has {len(comb_freqs)} tones ({comb_freqs[0]}..{comb_freqs[-1]} Hz)")

    # =========================================================================
    # B1: Filterbank Topology (Magnitude AND Phase across all 3 mechanical modes)
    # =========================================================================
    print("\n=== B1: Filterbank Magnitude & Phase Topology ===")
    b1_cases = [
        ("AID44_Disp_80Hz", "AID44", 2, base_isolate(ctrl_disp=1), 77.0, 0.95),
        ("AID44_Disp_200Hz", "AID44", 2, base_isolate(ctrl_disp=1), 193.0, 0.95),
        ("AID44_Disp_522Hz", "AID44", 2, base_isolate(ctrl_disp=1), 521.0, 0.95),
        ("AID44_Vel_650Hz", "AID44", 2, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 20.0}, 647.0, 0.50),
        ("AID44_Vel_293Hz", "AID44", 2, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 20.0}, 293.0, 0.80),
        ("AID37_Vel_521Hz_bw1", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 521.0, 0.50),
        ("AID37_Vel_521Hz_bw0", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0, ch_pid(0, LO_BANDWIDTH): 0.0}, 521.0, 0.50),
        ("AID37_Vel_521Hz_bw2", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0, ch_pid(0, LO_BANDWIDTH): 2.0}, 521.0, 0.50),
        ("AID37_Vel_521Hz_bc2_750", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0, ch_pid(0, LO_BC2): 750.0}, 521.0, 0.50),
        ("AID37_Vel_400Hz", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 397.0, 0.50),
        ("AID37_Vel_900Hz", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0}, 911.0, 0.50),
        ("AID37_Peak_UseFast0_1kHz", "AID37", 4, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 997.0, 1.80),
        ("AID37_Peak_UseFast0_400Hz", "AID37", 4, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 397.0, 1.80),
        ("AID37_Peak_UseFast0_4kHz", "AID37", 4, {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}, 3989.0, 1.80),
        ("AID37_Vel_521Hz_fblat0", "AID37", 4, {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 11.0, PID_FB_LATENCY: 0.0}, 521.0, 0.50),
    ]
    for name, aid, nch, prm, tfreq, tamp in b1_cases:
        out = probe_filterbank(aid, nch, prm, tfreq, tamp, comb_freqs)
        max_ph = max(abs(x["phase_deg"]) for x in out["tf"])
        min_mag = min(x["mag_db"] for x in out["tf"])
        # Sample a few key freqs for quick readout
        key_fs = [63, 160, 252, 400, 504, 635, 898, 1270, 2016, 4032]
        brief = {f: next((x["mag_db"] for x in out["tf"] if abs(x["f_hz"] - f) <= 15), None) for f in key_fs}
        print(f"  {name:26s}: trig={out['trig_cut_db']:+7.3f}dB (ph={out['trig_phase_deg']:+6.2f}deg) | max|ph|={max_ph:6.2f}deg | min_comb={min_mag:+7.2f}dB | ref_err={out['ref_max_mag_err_db']:.4f}dB/{out['ref_max_phase_err_deg']:.2f}deg")
        res["B1_filterbank_topology"][name] = out

    # =========================================================================
    # B2: Exact VelocityLimit0..2, IgnoreLow/High, and Masking Law
    # =========================================================================
    print("\n=== B2.1: Dense Velocity Frequency Sweep (AID37 & AID44) ===")
    sweep_freqs = [80, 120, 160, 200, 250, 300, 350, 400, 450, 521, 600, 700, 800, 900, 1000, 1200, 1500, 2000, 3000]
    b2_sweep = {}
    for aid, nch, amp in [("AID37", 4, 0.50), ("AID44", 2, 0.50)]:
        b2_sweep[aid] = {"default_maxatt": [], "unclamped_36dB": []}
        for mode, max_att in [("default_maxatt", None), ("unclamped_36dB", 36.0)]:
            prm = base_isolate(ctrl_vel=1)
            if max_att is not None:
                prm[ch_pid(0, LO_MAX_VEL_ATT)] = max_att
            for f in sweep_freqs:
                m = single_tone_meas(aid, nch, prm, float(f), amp)
                m["f_hz"] = f
                b2_sweep[aid][mode].append(m)
        print(f"  --- {aid} unclamped (MaxVelAtt=36dB, amp=0.50) ---")
        for m in b2_sweep[aid]["unclamped_36dB"]:
            print(f"    f={m['f_hz']:4d}Hz: gain={m['gain_db']:+7.3f}dB  v_out={m['v_out_ms']:.5f} m/s")
    res["B2_velocity_limits_and_masking"]["dense_freq_sweep"] = b2_sweep

    print("\n=== B2.2: Parameter Ablation (VelocityLimit0/1/2 & IgnoreLow/High) ===")
    ablation = {}
    test_fs = [120, 160, 250, 400, 521, 600, 900, 1200, 2000]
    for aid, nch, base_vlims in [
        ("AID37", 4, (0.0455781, 0.0970921, 0.203126)),
        ("AID44", 2, (0.600095, 0.702066, 1.09746)),
    ]:
        ablation[aid] = {}
        variants = [
            ("baseline", {}),
            ("vlim0_x2", {ch_pid(0, LO_VLIM0): base_vlims[0] * 2.0}),
            ("vlim1_x2", {ch_pid(0, LO_VLIM1): base_vlims[1] * 2.0}),
            ("vlim2_x2", {ch_pid(0, LO_VLIM2): base_vlims[2] * 2.0}),
            ("ignLo0_ignHi0", {ch_pid(0, LO_VEL_IGN_LO): 0.0, ch_pid(0, LO_VEL_IGN_HI): 0.0}),
            ("ignLo1_ignHi0", {ch_pid(0, LO_VEL_IGN_LO): 1.0, ch_pid(0, LO_VEL_IGN_HI): 0.0}),
            ("ignLo0_ignHi1", {ch_pid(0, LO_VEL_IGN_LO): 0.0, ch_pid(0, LO_VEL_IGN_HI): 1.0}),
        ]
        for vname, extra in variants:
            prm = {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 36.0, **extra}
            row = {}
            for f in test_fs:
                m = single_tone_meas(aid, nch, prm, float(f), 0.70)
                row[f"{f}Hz"] = {"gain_db": m["gain_db"], "v_out": m["v_out_ms"]}
            ablation[aid][vname] = row
            summary = " ".join(f"{f}:{row[f'{f}Hz']['v_out']:.3f}" for f in [160, 400, 521, 900, 1200, 2000])
            print(f"  {aid} {vname:15s}: v_out(m/s) -> {summary}")
    res["B2_velocity_limits_and_masking"]["ablation"] = ablation

    print("\n=== B2.3: Masking Law Sweep (Masker Level & Frequency + MaskEnergy0..3 + VelocityLimit0..2) ===")
    masking = {}
    # Sweep 10 kHz masker level on AID37 (521 Hz probe) and AID44 (650 Hz probe)
    for aid, nch, pf, pa, base_vlims in [
        ("AID37", 4, 521.0, 0.50, (0.0455781, 0.0970921, 0.203126)),
        ("AID44", 2, 650.0, 0.50, (0.600095, 0.702066, 1.09746)),
    ]:
        prm = {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 36.0}
        lvl_scan = []
        for mdb in [-999, -60, -48, -42, -36, -30, -24, -18, -12, -9, -6, -3, 0]:
            ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0)) * 0.5  # keep peak safe (<1.0)
            # Wait: let's measure EXACT masker dBFS = 20*log10(ma)
            ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0))
            if ma > 0.95:
                ma = 0.95
            m = single_tone_meas(aid, nch, prm, pf, pa, extra_tone=(10000.0, ma) if ma > 0 else None)
            lvl_scan.append({"masker_db": mdb, "masker_amp": round(ma, 6), "gain_db": m["gain_db"], "v_out_ms": m["v_out_ms"]})
        masking[f"{aid}_10kHz_level_scan"] = lvl_scan
        print(f"  --- {aid} {pf}Hz probe vs 10 kHz masker level ---")
        for r in lvl_scan:
            print(f"    mask={r['masker_db']:4d}dBFS: gain={r['gain_db']:+7.3f}dB  v_out={r['v_out_ms']:.5f} m/s")

        # Now perturb vlim0, vlim1, vlim2 under -6 dBFS 10 kHz masker!
        vlim_under_mask = {}
        for vname, extra in [
            ("base", {}),
            ("vlim0_x2", {ch_pid(0, LO_VLIM0): base_vlims[0] * 2.0}),
            ("vlim1_x2", {ch_pid(0, LO_VLIM1): base_vlims[1] * 2.0}),
            ("vlim2_x2", {ch_pid(0, LO_VLIM2): base_vlims[2] * 2.0}),
        ]:
            p2 = {**prm, **extra}
            m0 = single_tone_meas(aid, nch, p2, pf, pa, extra_tone=(10000.0, 0.01))   # -40 dBFS
            m1 = single_tone_meas(aid, nch, p2, pf, pa, extra_tone=(10000.0, 0.10))   # -20 dBFS
            m2 = single_tone_meas(aid, nch, p2, pf, pa, extra_tone=(10000.0, 0.50))   # -6 dBFS
            vlim_under_mask[vname] = {"m_m40": m0["v_out_ms"], "m_m20": m1["v_out_ms"], "m_m6": m2["v_out_ms"]}
            print(f"  {aid} {vname:10s} under 10kHz mask: -40dB->{m0['v_out_ms']:.4f}  -20dB->{m1['v_out_ms']:.4f}  -6dB->{m2['v_out_ms']:.4f} m/s")
        masking[f"{aid}_vlim_under_mask"] = vlim_under_mask

    # Masker frequency selectivity scan on AID37 (MaskBandMin=6987.55, MaskBandMax=12963.7)
    prm37 = {**base_isolate(ctrl_vel=1), ch_pid(0, LO_MAX_VEL_ATT): 36.0}
    mf_scan = []
    for mf in [3000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 16000]:
        m = single_tone_meas("AID37", 4, prm37, 521.0, 0.50, extra_tone=(float(mf), 0.50))
        mf_scan.append({"masker_hz": mf, "gain_db": m["gain_db"], "v_out_ms": m["v_out_ms"]})
    masking["AID37_masker_freq_scan"] = mf_scan
    print("  --- AID37 masker freq scan (amp=0.50, MaskBand=6988..12964 Hz) ---")
    print("   ", " ".join(f"{r['masker_hz']//1000}k:{r['v_out_ms']:.4f}" for r in mf_scan))
    res["B2_velocity_limits_and_masking"]["masking"] = masking

    # =========================================================================
    # B3: Precedence & Interaction (Disp + Vel + SamplePeak + Thermal + Power)
    # =========================================================================
    print("\n=== B3: Interaction & Precedence Matrix ===")
    b3 = {}
    # B3.1: Same-band interaction on AID44 (522 Hz @ 1.50 FS -> triggers Disp, Vel, Peak simultaneously!)
    for lbl, cfg in [
        ("Disp_only", base_isolate(ctrl_disp=1)),
        ("Vel_only", base_isolate(ctrl_vel=1)),
        ("Peak_only", {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 0}),
        ("PeakFast_only", {**base_isolate(ctrl_peak=1), PID_USE_FAST_PK: 1}),
        ("Disp+Vel", base_isolate(ctrl_disp=1, ctrl_vel=1)),
        ("Disp+Peak", {**base_isolate(ctrl_disp=1, ctrl_peak=1), PID_USE_FAST_PK: 0}),
        ("Vel+Peak", {**base_isolate(ctrl_vel=1, ctrl_peak=1), PID_USE_FAST_PK: 0}),
        ("Disp+Vel+Peak", {**base_isolate(ctrl_disp=1, ctrl_vel=1, ctrl_peak=1), PID_USE_FAST_PK: 0}),
        ("Disp+Vel+PeakFast", {**base_isolate(ctrl_disp=1, ctrl_vel=1, ctrl_peak=1), PID_USE_FAST_PK: 1}),
    ]:
        m = single_tone_meas("AID44", 2, cfg, 522.0, 1.50)
        b3[f"AID44_522Hz_1p5FS_{lbl}"] = m
        print(f"  AID44 522Hz@1.5FS {lbl:18s}: gain={m['gain_db']:+7.3f}dB  out_amp={m['out_amp']:.5f}")

    # B3.2: Cross-band interaction on AID44 (80 Hz @ 0.95 FS [Disp] + 650 Hz @ 0.50 FS [Vel])
    N = int(1.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x2 = np.zeros((N, 2), dtype=np.float32)
    x2[:, 0] = (0.95 * np.sin(2 * np.pi * 80.0 * t) + 0.50 * np.sin(2 * np.pi * 650.0 * t)).astype(np.float32)
    for lbl, cfg in [
        ("Disp_only", base_isolate(ctrl_disp=1)),
        ("Vel_only", base_isolate(ctrl_vel=1)),
        ("Disp+Vel", base_isolate(ctrl_disp=1, ctrl_vel=1)),
    ]:
        y2 = run_lsm("AID44", 2, x2, cfg)
        n0, lat, W = int(0.5 * SR), 352, int(0.6 * SR)
        w = np.hanning(W); ws = np.sum(w) / 2.0; tw = np.arange(W) / SR
        def gdb_f(f):
            ai = abs(np.sum(x2[n0:n0+W, 0] * w * np.exp(-2j*np.pi*f*tw)) / ws)
            ao = abs(np.sum(y2[n0+lat:n0+lat+W, 0] * w * np.exp(-2j*np.pi*f*tw)) / ws)
            return round(20.0 * math.log10(max(ao, 1e-12) / max(ai, 1e-12)), 4)
        g80, g650 = gdb_f(80.0), gdb_f(650.0)
        b3[f"AID44_dual_80_650_{lbl}"] = {"g80_db": g80, "g650_db": g650}
        print(f"  AID44 dual 80+650Hz {lbl:12s}: g80={g80:+7.3f}dB  g650={g650:+7.3f}dB")

    # B3.3: Thermal + Mechanical precedence on AID44 (long 20s 80 Hz @ 0.95 FS -> Disp ~-2.1 dB, Thermal ~-5.2 dB)
    # AND 522 Hz @ 0.95 FS (Vel ~-17.6 dB, Thermal ~-2.2 dB)
    N_th = int(22.0 * SR)
    t_th = np.arange(N_th, dtype=np.float64) / SR
    for f_th, amp_th, mech_key, mech_flag in [
        (80.0, 0.95, "Disp", PID_CTRL_DISP),
        (522.0, 0.95, "Vel", PID_CTRL_VEL),
        (1000.0, 1.50, "Peak", PID_CTRL_PEAK),
        (1000.0, 0.95, "Pwr", PID_CTRL_PWR),
    ]:
        xth = np.zeros((N_th, 2), dtype=np.float32)
        xth[:, 0] = (amp_th * np.sin(2 * np.pi * f_th * t_th)).astype(np.float32)
        g_res = {}
        for mname, cfg in [
            ("Temp_only", base_isolate(ctrl_temp=1)),
            (f"{mech_key}_only", {**base_isolate(), mech_flag: 1}),
            (f"Temp+{mech_key}", {**base_isolate(ctrl_temp=1), mech_flag: 1}),
        ]:
            yth = run_lsm("AID44", 2, xth, cfg)
            # Measure steady gain over last 1.0s
            n0, lat, W = int(20.5 * SR), 352, int(1.0 * SR)
            ri = float(np.sqrt(np.mean(xth[n0:n0+W, 0].astype(np.float64) ** 2)))
            ro = float(np.sqrt(np.mean(yth[n0+lat:n0+lat+W, 0].astype(np.float64) ** 2)))
            g_res[mname] = round(20.0 * math.log10(max(ro, 1e-12) / max(ri, 1e-12)), 4)
        b3[f"AID44_Temp_vs_{mech_key}_{int(f_th)}Hz"] = g_res
        print(f"  AID44 {int(f_th):4d}Hz Temp vs {mech_key:4s}: {g_res}")

    res["B3_precedence_interaction"] = b3

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
