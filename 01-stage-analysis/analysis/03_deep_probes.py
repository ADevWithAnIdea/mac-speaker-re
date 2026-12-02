#!/usr/bin/env python3
"""
Targeted black-box lab probes to identify the exact mathematical laws of:
  - LSM biquad compensator
  - Tone1/2/3 static filter types, volume morphing, and dynamic EQ gain curves
  - VirtBass dry vs wet harmonic path separation, ALC, and NLD waveform
  - Comp 4-band crossover (via public band-solo params), static compression curves, L/R linking
  - ControlFreakLF/HF limiter vs saturator separation (via public enable params), DeEsser, HF FIR
  - Norm steady-state loudness-to-gain curve
All probes and outputs are preserved under probes_deep/ and results/03_deep_id.json.
"""
import json
import os
import struct
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
HOST = os.path.join(BASE, "host")
STIM = os.path.join(BASE, "stimuli")
DEEP = os.path.join(BASE, "probes_deep")
RES = os.path.join(BASE, "results")
os.makedirs(DEEP, exist_ok=True)
SR = 48000
CMD_LOG = []


def write_wav_f32(path, data, sr=SR):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    n_frames, n_ch = data.shape
    raw = data.tobytes()
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 18, 3, n_ch, sr, sr * n_ch * 4, n_ch * 4, 32) + b"\x00\x00"
    fact = struct.pack("<4sII", b"fact", 4, n_frames)
    dc = struct.pack("<4sI", b"data", len(raw)) + raw
    with open(path, "wb") as f:
        f.write(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(fact) + len(dc), b"WAVE"))
        f.write(fmt)
        f.write(fact)
        f.write(dc)


def run_host(args):
    cmd = [HOST] + args
    CMD_LOG.append(" ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Failed: {' '.join(cmd)}\n{r.stderr}")


def load_f32(path, ch=2):
    return np.fromfile(path, dtype=np.float32).reshape(-1, ch)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms_db(x):
    return float(20.0 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)) + 1e-12))


def db2lin(d):
    return 10.0 ** (d / 20.0)


def fit_biquad_from_ir(h):
    """Exact least-squares IIR biquad fit (b0,b1,b2, a1,a2) to causal IR h[0..N-1]."""
    # h[n] + a1*h[n-1] + a2*h[n-2] = b0*d[n] + b1*d[n-1] + b2*d[n-2]
    # For n >= 3: h[n] = -a1*h[n-1] - a2*h[n-2] -> exact Prony/LS for (a1, a2)
    N = min(len(h), 2048)
    y = h[3:N]
    A = np.column_stack([-h[2:N-1], -h[1:N-2]])
    a1, a2 = np.linalg.lstsq(A, y, rcond=None)[0]
    b0 = h[0]
    b1 = h[1] + a1 * h[0]
    b2 = h[2] + a1 * h[1] + a2 * h[0]
    # Simulate IR
    hs = np.zeros(N, dtype=np.float64)
    for n in range(N):
        v = (b0 if n == 0 else (b1 if n == 1 else (b2 if n == 2 else 0.0)))
        if n >= 1: v -= a1 * hs[n - 1]
        if n >= 2: v -= a2 * hs[n - 2]
        hs[n] = v
    res_db = float(db(np.linalg.norm(h[:N] - hs) / (np.linalg.norm(h[:N]) + 1e-15)))
    # Compute pole/zero frequencies & Q via bilinear transform
    r_p = np.sqrt(a2)
    w_p = np.arccos(np.clip(-a1 / (2.0 * r_p), -1.0, 1.0))
    # Continuous equivalent via bilinear: s = 2*fs*(z-1)/(z+1)
    # Better: compute poles z_p = roots([1, a1, a2]), zeros z_z = roots([b0, b1, b2])
    zp = np.roots([1.0, a1, a2])
    zz = np.roots([b0, b1, b2])
    sp = 2.0 * SR * (zp - 1.0) / (zp + 1.0)
    sz = 2.0 * SR * (zz - 1.0) / (zz + 1.0)
    fp = float(np.abs(sp[0]) / (2.0 * np.pi))
    Qp = float(np.abs(sp[0]) / (-2.0 * np.real(sp[0])))
    fz = float(np.abs(sz[0]) / (2.0 * np.pi))
    Qz = float(np.abs(sz[0]) / (-2.0 * np.real(sz[0])))
    dc_gain_db = float(db((b0 + b1 + b2) / (1.0 + a1 + a2)))
    nyq_gain_db = float(db((b0 - b1 + b2) / (1.0 - a1 + a2)))
    return {
        "b": [float(b0), float(b1), float(b2)],
        "a": [1.0, float(a1), float(a2)],
        "fit_waveform_res_dB": round(res_db, 2),
        "pole_f_Hz": round(fp, 3), "pole_Q": round(Qp, 4),
        "zero_f_Hz": round(fz, 3), "zero_Q": round(Qz, 4),
        "dc_gain_dB": round(dc_gain_db, 4), "nyq_gain_dB": round(nyq_gain_db, 4),
    }


def main():
    results = {}

    # -------------------------------------------------------------------------
    # 1. LSM EXACT BIQUAD FIT
    # -------------------------------------------------------------------------
    print("=== 1. LSM EXACT BIQUAD FIT ===")
    h_lsm = np.load(os.path.join(RES, "lsm_ir.npz"))["h"]
    lsm_fit = fit_biquad_from_ir(h_lsm[:, 0].astype(np.float64))
    print("  LSM LW biquad:", lsm_fit)
    results["LSM_biquad"] = lsm_fit

    # -------------------------------------------------------------------------
    # 2. VIRT_BASS DRY vs WET SEPARATION, ALC CURVE, L-ONLY COUPLING, NLD WAVEFORM
    # -------------------------------------------------------------------------
    print("\n=== 2. VIRT_BASS EXACT SEPARATION & NLD ANALYSIS ===")
    # Generate 60 Hz stepped-level sine (-60 to 0 dBFS in 6 dB steps, 1.0s each)
    vb_lvls = list(range(-60, 1, 6))
    segs = [np.zeros((int(0.2 * SR), 2), dtype=np.float32)]
    for lv in vb_lvls:
        t = np.arange(SR) / SR
        s = (db2lin(lv) * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
        segs.append(np.stack([s, s], axis=1))
    vb_lvl_wav = os.path.join(DEEP, "vb_60hz_levels.wav")
    write_wav_f32(vb_lvl_wav, np.vstack(segs))

    # L-only 60 Hz -20 dBFS sine (2s)
    t2 = np.arange(2 * SR) / SR
    s60L = np.zeros((2 * SR, 2), dtype=np.float32)
    s60L[:, 0] = (db2lin(-20.0) * np.sin(2.0 * np.pi * 60.0 * t2)).astype(np.float32)
    vb_60L_wav = os.path.join(DEEP, "vb_60hz_Lonly.wav")
    write_wav_f32(vb_60L_wav, s60L)

    # Run VirtBass: stock, dry-only (param 7=-100), wet-only (param 8=-100)
    imp_wav = os.path.join(STIM, "impulse_LR_m40.wav")
    run_host(["-O", "VirtBass", "-p", "VirtBass:7=-100", imp_wav, os.path.join(DEEP, "vb_dry_imp.f32")])
    run_host(["-O", "VirtBass", "-p", "VirtBass:8=-100", imp_wav, os.path.join(DEEP, "vb_wet_imp.f32")])
    run_host(["-O", "VirtBass", "-p", "VirtBass:7=-100", vb_lvl_wav, os.path.join(DEEP, "vb_dry_60.f32")])
    run_host(["-O", "VirtBass", "-p", "VirtBass:8=-100", vb_lvl_wav, os.path.join(DEEP, "vb_wet_60.f32")])
    run_host(["-O", "VirtBass", vb_lvl_wav, os.path.join(DEEP, "vb_full_60.f32")])
    run_host(["-O", "VirtBass", "-p", "VirtBass:8=-100", vb_60L_wav, os.path.join(DEEP, "vb_wet_60L.f32")])
    run_host(["-O", "VirtBass", "-p", "VirtBass:7=-100", vb_60L_wav, os.path.join(DEEP, "vb_dry_60L.f32")])
    # Also test ALC=0 (param 0=0) on vb_60hz_levels!
    run_host(["-O", "VirtBass", "-p", "VirtBass:0=0", "-p", "VirtBass:8=-100", vb_lvl_wav, os.path.join(DEEP, "vb_wet_noALC_60.f32")])

    y_dry_imp = load_f32(os.path.join(DEEP, "vb_dry_imp.f32"), 2) / db2lin(-40.0)
    H_vbdry = np.fft.rfft(y_dry_imp[4800+2:4800+2+16384, 0])
    f16 = np.fft.rfftfreq(16384, 1.0 / SR)
    vb_dry_fr = {str(fq): round(float(db(H_vbdry[int(np.argmin(np.abs(f16 - fq)))])), 3)
                 for fq in [30, 50, 80, 100, 120, 150, 200, 300, 500, 1000, 5000]}
    print("  VirtBass DRY path FR (HarmonicGain=-100 dB):", vb_dry_fr)

    y_wet60 = load_f32(os.path.join(DEEP, "vb_wet_60.f32"), 2)
    y_wet_noalc = load_f32(os.path.join(DEEP, "vb_wet_noALC_60.f32"), 2)
    y_dry60 = load_f32(os.path.join(DEEP, "vb_dry_60.f32"), 2)
    y_full60 = load_f32(os.path.join(DEEP, "vb_full_60.f32"), 2)
    # Verify full == dry + wet?
    sum_res = float(db(np.linalg.norm(y_full60 - (y_dry60 + y_wet60)) / (np.linalg.norm(y_full60) + 1e-15)))
    print(f"  VirtBass full vs (dry + wet) residual: {sum_res:.2f} dB")

    vb_alc_tbl = []
    cur = int(0.2 * SR)
    for lv in vb_lvls:
        s0 = cur + int(0.4 * SR)
        N = int(0.5 * SR)  # 0.5 s = 30 exact cycles of 60 Hz
        Yw = np.fft.rfft(y_wet60[s0:s0+N, 0]) / (N / 2)
        Yn = np.fft.rfft(y_wet_noalc[s0:s0+N, 0]) / (N / 2)
        in_a = db2lin(lv)
        b1, b2, b3, b5 = 30, 60, 90, 150  # 60, 120, 180, 300 Hz in 0.5s FFT
        row = {
            "in_dBFS": lv,
            "alc_1f_rel": round(float(db(abs(Yw[b1]) / in_a)), 2),
            "alc_3f_rel": round(float(db(abs(Yw[b3]) / in_a)), 2),
            "alc_5f_rel": round(float(db(abs(Yw[b5]) / in_a)), 2),
            "noALC_1f_rel": round(float(db(abs(Yn[b1]) / in_a)), 2),
            "noALC_3f_rel": round(float(db(abs(Yn[b3]) / in_a)), 2),
            "noALC_5f_rel": round(float(db(abs(Yn[b5]) / in_a)), 2),
        }
        vb_alc_tbl.append(row)
        print(f"    60Hz {lv:3d} dBFS | ALC(1f/3f/5f): {row['alc_1f_rel']:+6.2f}/{row['alc_3f_rel']:+6.2f}/{row['alc_5f_rel']:+6.2f} | noALC: {row['noALC_1f_rel']:+6.2f}/{row['noALC_3f_rel']:+6.2f}/{row['noALC_5f_rel']:+6.2f}")
        cur += SR

    # Check L-only 60 Hz wet & dry coupling
    y_w60L = load_f32(os.path.join(DEEP, "vb_wet_60L.f32"), 2)
    y_d60L = load_f32(os.path.join(DEEP, "vb_dry_60L.f32"), 2)
    wet_L_vs_R = float(db(np.linalg.norm(y_w60L[SR:, 0] - y_w60L[SR:, 1]) / (np.linalg.norm(y_w60L[SR:, 0]) + 1e-15)))
    dry_R_leak = float(db(np.linalg.norm(y_d60L[SR:, 1]) / (np.linalg.norm(y_d60L[SR:, 0]) + 1e-15)))
    print(f"  VirtBass L-only 60 Hz: wet(L-R)={wet_L_vs_R:.2f} dB (MONO SUM!), dry R leak={dry_R_leak:.2f} dB")
    results["VirtBass_deep"] = {
        "dry_fr_dB": vb_dry_fr,
        "full_vs_dry_plus_wet_res_dB": sum_res,
        "wet_L_vs_R_diff_dB": wet_L_vs_R,
        "dry_R_leak_dB": dry_R_leak,
        "alc_level_table": vb_alc_tbl,
    }

    # -------------------------------------------------------------------------
    # 3. COMP 4-BAND CROSSOVER (via public band-solo) & FINE COMPRESSION CURVES
    # -------------------------------------------------------------------------
    print("\n=== 3. COMP 4-BAND CROSSOVER & FINE STATIC CURVES ===")
    solo_ids = [12, 25, 38, 51]
    band_irs = []
    for bi, sid in enumerate(solo_ids):
        out_f = os.path.join(DEEP, f"comp_band{bi}_imp.f32")
        run_host(["-O", "Comp", "-p", f"Comp:{sid}=1", imp_wav, out_f])
        yb = load_f32(out_f, 2)[4800:4800+16384, 0] / db2lin(-40.0)
        band_irs.append(yb)
    band_sum = sum(band_irs)
    y_comp_full = load_f32(os.path.join(BASE, "isolated", "Comp__impulse_LR_m40_v100.f32"), 2)[4800:4800+16384, 0] / db2lin(-40.0)
    xover_sum_res = float(db(np.linalg.norm(band_sum - y_comp_full) / np.linalg.norm(y_comp_full)))
    print(f"  Comp sum(4 solo bands) vs full IR residual: {xover_sum_res:.2f} dB")
    # Print band magnitudes at crossover edges (100, 200, 500, 1103, 3000, 7982, 12000 Hz)
    Hb = [np.fft.rfft(b) for b in band_irs]
    Hsum = np.fft.rfft(band_sum)
    comp_xover_pts = {}
    for fq in [50, 100, 200, 500, 1103, 3000, 7982, 12000, 16000]:
        idx = int(np.argmin(np.abs(f16 - fq)))
        vals = [round(float(db(Hb[bi][idx])), 2) for bi in range(4)] + [round(float(db(Hsum[idx])), 2)]
        comp_xover_pts[str(fq)] = vals
        print(f"    {fq:5d} Hz: B0={vals[0]:6.2f}  B1={vals[1]:6.2f}  B2={vals[2]:6.2f}  B3={vals[3]:6.2f}  Sum={vals[4]:6.2f}")
    np.savez(os.path.join(RES, "comp_band_irs.npz"), b0=band_irs[0], b1=band_irs[1], b2=band_irs[2], b3=band_irs[3])

    # Fine compression curve: 100, 500, 3000, 12000 Hz from -45 to 0 dBFS in 3 dB steps (0.4s each)
    comp_lvls = list(range(-45, 1, 3))
    comp_freqs = [100.0, 500.0, 3000.0, 12000.0]
    segs = [np.zeros((int(0.1 * SR), 2), dtype=np.float32)]
    for fq in comp_freqs:
        for lv in comp_lvls:
            t = np.arange(int(0.4 * SR)) / SR
            s = (db2lin(lv) * np.sqrt(2.0) * np.sin(2.0 * np.pi * fq * t)).astype(np.float32)  # exact RMS = lv dBFS!
            segs.append(np.stack([s, s], axis=1))
        segs.append(np.zeros((int(0.2 * SR), 2), dtype=np.float32))
    comp_curve_wav = os.path.join(DEEP, "comp_fine_curves.wav")
    write_wav_f32(comp_curve_wav, np.vstack(segs))
    run_host(["-O", "Comp", comp_curve_wav, os.path.join(DEEP, "comp_fine_out.f32")])
    y_cfine = load_f32(os.path.join(DEEP, "comp_fine_out.f32"), 2)

    comp_curves = {}
    cur = int(0.1 * SR)
    for bi, fq in enumerate(comp_freqs):
        rows = []
        for lv in comp_lvls:
            s0 = cur + int(0.2 * SR)
            s1 = cur + int(0.38 * SR)
            out_rms = rms_db(y_cfine[s0:s1, 0])
            rows.append({"in_rms_dBFS": lv, "out_rms_dBFS": round(out_rms, 3), "gain_dB": round(out_rms - lv, 3)})
            cur += int(0.4 * SR)
        cur += int(0.2 * SR)
        comp_curves[f"B{bi}_{int(fq)}Hz"] = rows
        # Print slope at top (-15 -> -3 dBFS) and quiet gain (-45 dBFS)
        g_q = rows[0]["gain_dB"]
        g_m15 = [r for r in rows if r["in_rms_dBFS"] == -15][0]["gain_dB"]
        g_m3 = [r for r in rows if r["in_rms_dBFS"] == -3][0]["gain_dB"]
        slope = ((g_m3 - 3) - (g_m15 - 15)) / 12.0
        eff_ratio = 1.0 / max(slope, 1e-6)
        print(f"  Comp B{bi} ({int(fq):5d} Hz): quiet={g_q:+5.2f} dB, @-15={g_m15:+5.2f}, @-3={g_m3:+5.2f}, eff_ratio={eff_ratio:.2f}:1")

    # L/R linking test on Comp: L = -6 dBFS 500Hz, R = -40 dBFS 500Hz (1s)
    t1 = np.arange(SR) / SR
    lr_test = np.stack([
        db2lin(-6.0) * np.sqrt(2.0) * np.sin(2*np.pi*500*t1),
        db2lin(-40.0) * np.sqrt(2.0) * np.sin(2*np.pi*500*t1),
    ], axis=1).astype(np.float32)
    lr_wav = os.path.join(DEEP, "lr_link_500hz.wav")
    write_wav_f32(lr_wav, lr_test)
    run_host(["-O", "Comp", lr_wav, os.path.join(DEEP, "comp_lr_link.f32")])
    y_clr = load_f32(os.path.join(DEEP, "comp_lr_link.f32"), 2)
    gL_c = rms_db(y_clr[SR//2:, 0]) - (-6.0)
    gR_c = rms_db(y_clr[SR//2:, 1]) - (-40.0)
    print(f"  Comp L/R linking (L=-6, R=-40 dBFS 500Hz): gL={gL_c:+.3f} dB, gR={gR_c:+.3f} dB (diff={gR_c-gL_c:+.3f} dB)")
    results["Comp_deep"] = {
        "xover_sum_res_dB": xover_sum_res,
        "xover_pts": comp_xover_pts,
        "curves": comp_curves,
        "lr_link": {"gL_dB": round(gL_c, 3), "gR_dB": round(gR_c, 3)},
    }

    # -------------------------------------------------------------------------
    # 4. CONTROLFREAK LF & HF: LIMITER vs SATURATOR vs DE-ESSER vs HF FIR
    # -------------------------------------------------------------------------
    print("\n=== 4. CONTROLFREAK LF & HF: LIMITER vs SATURATOR SEPARATION ===")
    # 1 kHz sine ramp from -40 dBFS to +6 dBFS peak (and a slow DC/triangle ramp for exact static waveshaper!)
    t_ramp = np.linspace(-2.0, 2.0, SR, dtype=np.float32)  # linear ramp -2..+2 for waveshaper!
    ramp_wav = os.path.join(DEEP, "dc_ramp.wav")
    write_wav_f32(ramp_wav, np.stack([t_ramp, t_ramp], axis=1))

    cf_deep = {}
    for box, lat_cf in [("ControlFreakLF", 24), ("ControlFreakHF", 48)]:
        # Limiter OFF (param 14=0), Saturation ON (param 16=1) -> pure saturator!
        run_host(["-O", box, "-p", f"{box}:14=0", ramp_wav, os.path.join(DEEP, f"{box}_satonly_ramp.f32")])
        run_host(["-O", box, "-p", f"{box}:14=0", imp_wav, os.path.join(DEEP, f"{box}_satonly_imp.f32")])
        # Limiter ON (param 14=1), Saturation OFF (param 16=0) -> pure limiter!
        run_host(["-O", box, "-p", f"{box}:16=0", imp_wav, os.path.join(DEEP, f"{box}_limonly_imp.f32")])
        run_host(["-O", box, "-p", f"{box}:16=0", os.path.join(STIM, "stepped_pink.wav"), os.path.join(DEEP, f"{box}_limonly_pink.f32")])
        # L/R link check on lr_wav
        run_host(["-O", box, lr_wav, os.path.join(DEEP, f"{box}_lr_link.f32")])

        y_sat = load_f32(os.path.join(DEEP, f"{box}_satonly_ramp.f32"), 2)
        y_lim_imp = load_f32(os.path.join(DEEP, f"{box}_limonly_imp.f32"), 2) / db2lin(-40.0)
        y_sat_imp = load_f32(os.path.join(DEEP, f"{box}_satonly_imp.f32"), 2) / db2lin(-40.0)
        # Measure small-signal gain of sat-only vs lim-only
        g_sat_imp = float(db(np.sum(y_sat_imp[4800:4800+256, 0])))
        g_lim_imp = float(db(np.sum(y_lim_imp[4800:4800+256, 0])))
        # Sample static waveshaper curve y(x) at x = 0.01, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0
        ws = {}
        for xv in [0.01, 0.1, 0.25, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 1.9]:
            idx = int(np.argmin(np.abs(t_ramp - xv)))
            if idx + lat_cf < len(y_sat):
                ws[str(xv)] = round(float(y_sat[idx + lat_cf, 0]), 6)
        # Check L/R linking
        y_cflr = load_f32(os.path.join(DEEP, f"{box}_lr_link.f32"), 2)
        gL_cf = rms_db(y_cflr[SR//2:, 0]) - (-6.0)
        gR_cf = rms_db(y_cflr[SR//2:, 1]) - (-40.0)
        print(f"  {box}: sat_only_DC_gain={g_sat_imp:+.4f} dB, lim_only_DC_gain={g_lim_imp:+.4f} dB, L/R link gL={gL_cf:+.3f} gR={gR_cf:+.3f}")
        print(f"    waveshaper y(x): {ws}")
        cf_deep[box] = {
            "sat_only_dc_gain_dB": round(g_sat_imp, 4),
            "lim_only_dc_gain_dB": round(g_lim_imp, 4),
            "waveshaper": ws,
            "lr_link": {"gL_dB": round(gL_cf, 3), "gR_dB": round(gR_cf, 3)},
        }
        if box == "ControlFreakHF":
            # Save the exact linear-phase oversampling FIR impulse response of ControlFreakHF!
            h_cfhf = y_sat_imp[4800:4800+256, 0]
            np.savez(os.path.join(RES, "cfhf_ir.npz"), h=h_cfhf)
    results["ControlFreak_deep"] = cf_deep

    # -------------------------------------------------------------------------
    # 5. NORM STEADY-STATE LOUDNESS-TO-GAIN CURVE (8s per level)
    # -------------------------------------------------------------------------
    print("\n=== 5. NORM STEADY-STATE GAIN CURVE ===")
    rng = np.random.default_rng(12345)
    norm_lvls = [-55, -45, -35, -30, -25, -20, -15, -12, -9, -6, -3]
    norm_curve = []
    # Run each level independently from fresh reset (8s pink noise) so no history contamination!
    w = rng.standard_normal(8 * SR)
    W = np.fft.rfft(w)
    f8 = np.fft.rfftfreq(8 * SR, 1.0 / SR)
    sc = np.zeros_like(f8)
    sc[f8 >= 15.0] = 1.0 / np.sqrt(f8[f8 >= 15.0])
    pink8 = np.fft.irfft(W * sc, n=8 * SR)
    pink8 = (pink8 / np.sqrt(np.mean(pink8**2))).astype(np.float32)
    for lv in norm_lvls:
        pw = os.path.join(DEEP, f"norm_pink_{abs(lv)}.wav")
        of = os.path.join(DEEP, f"norm_pink_{abs(lv)}_out.f32")
        x8 = np.stack([pink8 * db2lin(lv), pink8 * db2lin(lv)], axis=1)
        write_wav_f32(pw, x8)
        run_host(["-O", "Norm", pw, of])
        y8 = load_f32(of, 2)
        g_early = rms_db(y8[int(0.2*SR)+144:int(0.5*SR)+144, 0]) - lv
        g_mid = rms_db(y8[int(2.0*SR)+144:int(3.0*SR)+144, 0]) - lv
        g_late = rms_db(y8[int(6.0*SR)+144:int(7.8*SR)+144, 0]) - lv
        norm_curve.append({"in_dBFS": lv, "g_0.2_0.5s": round(g_early, 3), "g_2_3s": round(g_mid, 3), "g_6_7.8s": round(g_late, 3), "out_late_dBFS": round(lv + g_late, 3)})
        print(f"  Norm pink {lv:3d} dBFS: 0.3s={g_early:+6.2f}, 2.5s={g_mid:+6.2f}, 7s={g_late:+6.2f} dB -> out={lv+g_late:+6.2f} dBFS")
    results["Norm_steady_curve"] = norm_curve

    # -------------------------------------------------------------------------
    # 6. TONE1 & TONE2 FINE DYNAMIC EQ CURVE (1 dB steps at 575, 120, 400, 1910 Hz)
    # -------------------------------------------------------------------------
    print("\n=== 6. TONE1 & TONE2 FINE DYNAMIC EQ CURVES ===")
    td_lvls = list(range(-40, -3, 2))
    td_freqs = [575.0, 120.0, 400.0, 1910.0]
    segs = [np.zeros((int(0.1 * SR), 2), dtype=np.float32)]
    for fq in td_freqs:
        for lv in td_lvls:
            t = np.arange(int(0.5 * SR)) / SR
            s = (db2lin(lv) * np.sqrt(2.0) * np.sin(2*np.pi*fq*t)).astype(np.float32)  # exact RMS = lv dBFS
            segs.append(np.stack([s, s], axis=1))
        segs.append(np.zeros((int(0.3 * SR), 2), dtype=np.float32))
    td_wav = os.path.join(DEEP, "tone_dyn_fine.wav")
    write_wav_f32(td_wav, np.vstack(segs))
    run_host(["-O", "Tone1", "-v", "1.0", td_wav, os.path.join(DEEP, "tone1_dyn_fine.f32")])
    run_host(["-O", "Tone2", "-v", "1.0", td_wav, os.path.join(DEEP, "tone2_dyn_fine_v100.f32")])
    run_host(["-O", "Tone2", "-v", "0.5", td_wav, os.path.join(DEEP, "tone2_dyn_fine_v050.f32")])

    tone_fine = {}
    for tag, fn in [("Tone1_v100", "tone1_dyn_fine.f32"), ("Tone2_v100", "tone2_dyn_fine_v100.f32"), ("Tone2_v050", "tone2_dyn_fine_v050.f32")]:
        yt = load_f32(os.path.join(DEEP, fn), 2)
        tone_fine[tag] = {}
        cur = int(0.1 * SR)
        for fq in td_freqs:
            rows = []
            for lv in td_lvls:
                s0 = cur + int(0.3 * SR)
                s1 = cur + int(0.48 * SR)
                g = rms_db(yt[s0:s1, 0]) - lv
                rows.append({"in_rms_dBFS": lv, "gain_dB": round(g, 3)})
                cur += int(0.5 * SR)
            cur += int(0.3 * SR)
            tone_fine[tag][f"{int(fq)}Hz"] = rows
            if (tag.startswith("Tone1") and fq == 575.0) or (tag.startswith("Tone2") and fq in (120.0, 400.0, 1910.0)):
                gs_str = " ".join(f"{r['in_rms_dBFS']}:{r['gain_dB']:+.2f}" for r in rows[::2])
                print(f"  {tag:10s} {int(fq):4d}Hz | {gs_str}")
    results["Tone_dyn_fine"] = tone_fine

    with open(os.path.join(DEEP, "deep_commands.log"), "w") as f:
        f.write("\n".join(CMD_LOG) + "\n")
    with open(os.path.join(RES, "03_deep_id.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results/03_deep_id.json")


if __name__ == "__main__":
    main()
