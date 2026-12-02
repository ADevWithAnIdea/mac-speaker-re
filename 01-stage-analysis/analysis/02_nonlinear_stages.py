#!/usr/bin/env python3
"""
Detailed black-box analysis of all nonlinear / dynamic stages:
  01_Norm, 02_VirtBass, 03_Tone1, 05_Tone2, 07_Comp, 09_ControlFreakLF/HF.
Saves raw measurement JSON tables to results/02_nonlinear_stages.json.
"""
import json
import os
import struct
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
STIM = os.path.join(BASE, "stimuli")
ISO = os.path.join(BASE, "isolated")
CAP = os.path.join(BASE, "captures")
RES = os.path.join(BASE, "results")
SR = 48000


def read_wav_f32(path):
    with open(path, "rb") as f:
        raw = f.read()
    pos = 12
    n_ch = 2
    while pos + 8 <= len(raw):
        cid = raw[pos:pos+4]
        csz = struct.unpack("<I", raw[pos+4:pos+8])[0]
        body = raw[pos+8:pos+8+csz]
        if cid == b"fmt ":
            _, n_ch, _, _, _, _ = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            return np.frombuffer(body, dtype=np.float32).reshape(-1, n_ch).copy()
        pos += 8 + csz + (csz & 1)
    raise ValueError(path)


def load_f32(path, ch=2):
    return np.fromfile(path, dtype=np.float32).reshape(-1, ch)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms_db(x):
    return float(20.0 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)) + 1e-12))


def main():
    out = {}

    # =========================================================================
    # 1. NORM (01_Norm)
    # =========================================================================
    print("=== 1. NORM (AULoudnessNormalizer) ===")
    x_pink = read_wav_f32(os.path.join(STIM, "stepped_pink.wav"))
    y_norm = load_f32(os.path.join(ISO, "Norm__stepped_pink_v100.f32"), 2)
    # Check startup & steady-state gain on each 3s step (-50, -35, -20, -10, -3 dBFS)
    levels = [-50, -35, -20, -10, -3]
    norm_steps = []
    # Align by 144-sample latency
    lat = 144
    for i, lv in enumerate(levels):
        s0 = (1 + i * 3) * SR
        # Measure early (0.1-0.3s), mid (1.0-1.5s), late (2.2-2.8s) of each 3s step
        segs = {}
        for tag, a, b in [("0.1-0.3s", 0.1, 0.3), ("1.0-1.5s", 1.0, 1.5), ("2.2-2.8s", 2.2, 2.8)]:
            i0 = s0 + int(a * SR)
            i1 = s0 + int(b * SR)
            xin = x_pink[i0:i1]
            yout = y_norm[i0+lat:i1+lat]
            gL = rms_db(yout[:, 0]) - rms_db(xin[:, 0])
            gR = rms_db(yout[:, 1]) - rms_db(xin[:, 1])
            # Check broadband scalar fidelity: fit scalar g on late segment
            g_fit = float(np.dot(xin[:, 0], yout[:, 0]) / (np.dot(xin[:, 0], xin[:, 0]) + 1e-15))
            res = float(db(np.linalg.norm(yout[:, 0] - g_fit * xin[:, 0]) / (np.linalg.norm(yout[:, 0]) + 1e-15)))
            segs[tag] = {"gL_dB": round(gL, 3), "gR_dB": round(gR, 3), "scalar_res_dB": round(res, 2)}
        norm_steps.append({"in_dBFS": lv, "windows": segs})
        print(f"  Step {lv:3d} dBFS: early={segs['0.1-0.3s']['gL_dB']:+6.2f} dB, mid={segs['1.0-1.5s']['gL_dB']:+6.2f} dB, late L/R={segs['2.2-2.8s']['gL_dB']:+6.2f}/{segs['2.2-2.8s']['gR_dB']:+6.2f} dB (scalar_res={segs['2.2-2.8s']['scalar_res_dB']:.1f} dB)")

    # Check step_transients attack/release for Norm
    x_tr = read_wav_f32(os.path.join(STIM, "step_transients.wav"))
    y_norm_tr = load_f32(os.path.join(ISO, "Norm__step_transients_v100.f32"), 2)
    # Compute 5ms RMS gain trajectory
    win = 240  # 5ms
    nw = (len(x_tr) - lat) // win
    g_traj = []
    for k in range(nw):
        xs = x_tr[k*win:(k+1)*win, 0]
        ys = y_norm_tr[k*win+lat:(k+1)*win+lat, 0]
        g_traj.append(rms_db(ys) - rms_db(xs))
    g_traj = np.array(g_traj)
    t_traj = np.arange(nw) * (win / SR)
    # Print key time points around t=0..1s (startup), t=1.0s (-40->-6 attack), t=2.5s (-6->-40 release), t=4.0s (-40->-3 attack)
    pts_s = [0.05, 0.2, 0.5, 0.95, 1.005, 1.02, 1.05, 1.1, 1.2, 1.5, 2.45, 2.51, 2.55, 2.7, 3.0, 3.5, 3.95, 4.02, 4.1, 4.5, 4.95]
    norm_tr_pts = {f"{tp:.3f}s": round(float(g_traj[int(tp / (win/SR))]), 3) for tp in pts_s}
    print("  Norm transient gain trajectory (dB):", norm_tr_pts)
    # Check L/R linking on speech (L != R)
    x_sp = read_wav_f32(os.path.join(STIM, "speech.wav"))
    y_norm_sp = load_f32(os.path.join(CAP, "speech_v100_Poff", "01_Norm.f32"), 2)
    # Check sample-by-sample ratio y/x on L vs R where |x| > 0.01
    mask_lr = (np.abs(x_sp[:-lat, 0]) > 0.02) & (np.abs(x_sp[:-lat, 1]) > 0.02)
    gL_sp = y_norm_sp[lat:, 0][mask_lr] / x_sp[:-lat, 0][mask_lr]
    gR_sp = y_norm_sp[lat:, 1][mask_lr] / x_sp[:-lat, 1][mask_lr]
    lr_diff_db = float(np.median(np.abs(db(gL_sp) - db(gR_sp))))
    lr_p95_db = float(np.percentile(np.abs(db(gL_sp) - db(gR_sp)), 95))
    print(f"  Norm L/R gain diff on stereo speech: median={lr_diff_db:.5f} dB, p95={lr_p95_db:.5f} dB")
    out["Norm"] = {"steps": norm_steps, "transient_gain_dB": norm_tr_pts, "lr_diff_median_dB": lr_diff_db, "lr_diff_p95_dB": lr_p95_db}

    # =========================================================================
    # 2. VIRT_BASS (02_VirtBass)
    # =========================================================================
    print("\n=== 2. VIRT_BASS (AUVirtualBass) ===")
    x_bs = read_wav_f32(os.path.join(STIM, "bass_sines.wav"))
    y_vb = load_f32(os.path.join(ISO, "VirtBass__bass_sines_v100.f32"), 2)
    # Check L->R crosstalk on impulse_L_m40
    y_vb_L = load_f32(os.path.join(ISO, "VirtBass__impulse_L_m40_v100.f32"), 2)
    vb_xtalk_db = float(db(np.linalg.norm(y_vb_L[:, 1]) / (np.linalg.norm(y_vb_L[:, 0]) + 1e-15)))
    print(f"  VirtBass L->R coupling on impulse_L_m40: {vb_xtalk_db:.2f} dB")

    # Harmonic spectrum for each bass burst (40, 60, 80, 100, 150, 250 Hz at -20 and -6 dBFS)
    bass_freqs = [40.0, 60.0, 80.0, 100.0, 150.0, 250.0]
    vb_harm = []
    cur = int(0.5 * SR)
    for lv in [-20.0, -6.0]:
        for f0 in bass_freqs:
            # Middle 1.0s of the 1.5s burst (48000 samples = exact integer cycles for all f0!)
            s0 = cur + int(0.25 * SR)
            N = SR  # 1.0 s -> 1 Hz bin resolution!
            xin = x_bs[s0:s0+N, 0]
            yout = y_vb[s0+2:s0+2+N, 0]  # align 2-sample latency
            Xin = np.fft.rfft(xin) / (N / 2)
            Yout = np.fft.rfft(yout) / (N / 2)
            ref_bin = int(round(f0))
            in_mag = abs(Xin[ref_bin])
            in_ph = np.angle(Xin[ref_bin])
            harms = {}
            for h in range(1, 9):
                hb = int(round(h * f0))
                if hb < len(Yout):
                    rel_db = float(db(abs(Yout[hb]) / (in_mag + 1e-15)))
                    rel_ph = float(np.degrees(np.angle(Yout[hb]) - h * in_ph) % 360.0)
                    harms[f"{h}f"] = {"freq_Hz": hb, "rel_to_in_dB": round(rel_db, 2), "phase_deg": round(rel_ph, 1)}
            vb_harm.append({"in_dBFS": lv, "f0_Hz": f0, "harmonics": harms})
            h_str = "  ".join(f"{h}f:{harms[f'{h}f']['rel_to_in_dB']:+6.1f}" for h in range(1, 7))
            print(f"  lv={lv:5.1f} f0={f0:5.1f} Hz | {h_str}")
            cur += int(2.0 * SR)

    # Also check VirtBass linear transfer function on sweep_m35 (high frequencies > 400 Hz)
    x_sw = read_wav_f32(os.path.join(STIM, "sweep_m35.wav"))
    y_vb_sw = load_f32(os.path.join(ISO, "VirtBass__sweep_m35_v100.f32"), 2)
    # Compare FFT of sweep above 500 Hz
    Xsw = np.fft.rfft(x_sw[:, 0])
    Ysw = np.fft.rfft(y_vb_sw[:, 0])
    fsw = np.fft.rfftfreq(len(x_sw), 1.0 / SR)
    vb_hf = {}
    for fq in [40, 80, 100, 120, 150, 200, 300, 500, 1000, 2000, 5000, 10000]:
        m = (fsw >= fq * 0.95) & (fsw <= fq * 1.05)
        g = float(db(np.linalg.norm(Ysw[m]) / (np.linalg.norm(Xsw[m]) + 1e-15)))
        vb_hf[str(fq)] = round(g, 3)
    print("  VirtBass sweep_m35 band gain (dB):", vb_hf)
    out["VirtBass"] = {"L_to_R_xtalk_dB": vb_xtalk_db, "harmonics": vb_harm, "sweep_m35_gain_dB": vb_hf}

    # =========================================================================
    # 3. TONE1 & TONE2 DYNAMIC EQ + VOLUME MORPHING
    # =========================================================================
    print("\n=== 3. TONE1 & TONE2 DYNAMIC EQ (dynamic_probe across mvsc) ===")
    x_dp = read_wav_f32(os.path.join(STIM, "dynamic_probe.wav"))
    dyn_freqs = [100.0, 120.0, 207.0, 400.0, 500.0, 575.0, 611.0, 948.0, 1910.0, 3000.0, 12000.0]
    dyn_levels = [-40.0, -25.0, -15.0, -6.0]
    tone_dyn = {}
    for box in ["Tone1", "Tone2"]:
        tone_dyn[box] = {}
        print(f"  --- {box} ---")
        for vtag in ["v025", "v050", "v075", "v100"]:
            y_dp = load_f32(os.path.join(ISO, f"{box}__dynamic_probe_{vtag}.f32"), 2)
            tbl = {}
            cur = int(0.25 * SR)
            for fq in dyn_freqs:
                gains = []
                for lv in dyn_levels:
                    # Last 0.35s of each 0.75s step (settled!)
                    s0 = cur + int(0.35 * SR)
                    s1 = cur + int(0.70 * SR)
                    g = rms_db(y_dp[s0:s1, 0]) - rms_db(x_dp[s0:s1, 0])
                    gains.append(round(g, 3))
                    cur += int(0.75 * SR)
                cur += int(0.25 * SR)
                tbl[str(int(fq))] = gains
            tone_dyn[box][vtag] = tbl
            # Print compact table for v050 and v100
            if vtag in ("v025", "v050", "v100"):
                print(f"  {box} {vtag} (gain dB at -40 / -25 / -15 / -6 dBFS):")
                for fq in dyn_freqs:
                    gs = tbl[str(int(fq))]
                    delta = gs[-1] - gs[0]
                    if abs(delta) > 0.05 or vtag == "v100":
                        print(f"    {int(fq):5d} Hz: {gs[0]:+6.2f}  {gs[1]:+6.2f}  {gs[2]:+6.2f}  {gs[3]:+6.2f}  (Δ={delta:+6.2f} dB)")
    out["Tone_dynamic"] = tone_dyn

    # =========================================================================
    # 4. COMP (07_Comp, AUMeisterStueck 4-band compressor)
    # =========================================================================
    print("\n=== 4. COMP (AUMeisterStueck 4-band compressor) ===")
    y_comp_dp = load_f32(os.path.join(ISO, "Comp__dynamic_probe_v100.f32"), 2)
    comp_dp_tbl = {}
    cur = int(0.25 * SR)
    for fq in dyn_freqs:
        gains = []
        thds = []
        for lv in dyn_levels:
            s0 = cur + int(0.35 * SR)
            s1 = cur + int(0.70 * SR)
            g = rms_db(y_comp_dp[s0:s1, 0]) - rms_db(x_dp[s0:s1, 0])
            # Measure THD (energy outside fundamental bin)
            seg = y_comp_dp[s0:s1, 0]
            w = np.hanning(len(seg))
            S = np.abs(np.fft.rfft(seg * w))
            ff = np.fft.rfftfreq(len(seg), 1.0 / SR)
            fmask = np.abs(ff - fq) < 25.0
            fund_e = np.sum(S[fmask]**2)
            tot_e = np.sum(S**2)
            thd_db = float(10 * np.log10(max(tot_e - fund_e, 1e-18) / (fund_e + 1e-18)))
            gains.append(round(g, 3))
            thds.append(round(thd_db, 1))
            cur += int(0.75 * SR)
        cur += int(0.25 * SR)
        comp_dp_tbl[str(int(fq))] = {"gain_dB": gains, "thd_dB": thds}
        print(f"  Comp {int(fq):5d} Hz: gain={gains}  THD_dB={thds}")

    # Check Comp on stepped_pink (uncorrelated vs mono) for L/R linking
    y_comp_pk = load_f32(os.path.join(ISO, "Comp__stepped_pink_v100.f32"), 2)
    y_comp_pkm = load_f32(os.path.join(ISO, "Comp__stepped_pink_mono_v100.f32"), 2)
    x_pkm = read_wav_f32(os.path.join(STIM, "stepped_pink_mono.wav"))
    comp_pk_tbl = []
    for i, lv in enumerate(levels):
        s0 = (1 + i * 3) * SR + int(1.0 * SR)
        s1 = s0 + int(1.5 * SR)
        g_uL = rms_db(y_comp_pk[s0:s1, 0]) - rms_db(x_pink[s0:s1, 0])
        g_uR = rms_db(y_comp_pk[s0:s1, 1]) - rms_db(x_pink[s0:s1, 1])
        g_mL = rms_db(y_comp_pkm[s0:s1, 0]) - rms_db(x_pkm[s0:s1, 0])
        comp_pk_tbl.append({"in_dBFS": lv, "uncorr_L": round(g_uL, 3), "uncorr_R": round(g_uR, 3), "mono_L": round(g_mL, 3)})
        print(f"  Comp pink {lv:3d} dBFS: uncorr L/R={g_uL:+6.2f}/{g_uR:+6.2f} dB, mono={g_mL:+6.2f} dB")

    # Check Comp attack/release on step_transients (1 kHz)
    y_comp_tr = load_f32(os.path.join(ISO, "Comp__step_transients_v100.f32"), 2)
    win = 48  # 1ms
    nw = len(x_tr) // win
    cg = np.array([rms_db(y_comp_tr[k*win:(k+1)*win, 0]) - rms_db(x_tr[k*win:(k+1)*win, 0]) for k in range(nw)])
    cpts = [0.99, 1.001, 1.003, 1.005, 1.01, 1.02, 1.05, 1.1, 2.49, 2.505, 2.51, 2.52, 2.55, 2.6, 2.7, 3.0]
    comp_tr_pts = {f"{tp:.3f}s": round(float(cg[int(tp / (win/SR))]), 3) for tp in cpts}
    print("  Comp 1kHz transient gain (dB):", comp_tr_pts)
    out["Comp"] = {"dynamic_probe": comp_dp_tbl, "stepped_pink": comp_pk_tbl, "transient_gain_dB": comp_tr_pts}

    # =========================================================================
    # 5. CONTROLFREAK LF & HF (09_ControlFreak)
    # =========================================================================
    print("\n=== 5. CONTROLFREAK LF & HF ===")
    cf_out = {}
    for box, lat_cf in [("ControlFreakLF", 24), ("ControlFreakHF", 48)]:
        y_cf_dp = load_f32(os.path.join(ISO, f"{box}__dynamic_probe_v100.f32"), 2)
        y_cf_pk = load_f32(os.path.join(ISO, f"{box}__stepped_pink_v100.f32"), 2)
        y_cf_imp = load_f32(os.path.join(ISO, f"{box}__impulse_LR_m40_v100.f32"), 2) / (10**(-40/20))
        # Quiet frequency response
        Hcf = np.fft.rfft(y_cf_imp[4800:4800+4096, 0])
        f4 = np.fft.rfftfreq(4096, 1.0 / SR)
        fr = {str(fq): round(float(db(Hcf[int(np.argmin(np.abs(f4 - fq)))])), 4)
              for fq in [100, 1000, 5000, 10000, 15000, 18000, 20000, 22000]}
        # Stepped pink gain & peak output
        pk_tbl = []
        for i, lv in enumerate(levels):
            s0 = (1 + i * 3) * SR + int(1.0 * SR)
            s1 = s0 + int(1.5 * SR)
            g = rms_db(y_cf_pk[s0+lat_cf:s1+lat_cf, 0]) - rms_db(x_pink[s0:s1, 0])
            pk_out = float(db(np.max(np.abs(y_cf_pk[s0+lat_cf:s1+lat_cf, 0]))))
            pk_in = float(db(np.max(np.abs(x_pink[s0:s1, 0]))))
            pk_tbl.append({"in_rms_dBFS": lv, "in_pk_dBFS": round(pk_in, 2), "out_pk_dBFS": round(pk_out, 2), "gain_dB": round(g, 3)})
        # Dynamic probe at 1000/3000/12000 Hz (to see HF DeEsser at 10-12 kHz!)
        dp_tbl = {}
        cur = int(0.25 * SR)
        for fq in dyn_freqs:
            gs = []
            for lv in dyn_levels:
                s0 = cur + int(0.35 * SR)
                s1 = cur + int(0.70 * SR)
                gs.append(round(rms_db(y_cf_dp[s0+lat_cf:s1+lat_cf, 0]) - rms_db(x_dp[s0:s1, 0]), 3))
                cur += int(0.75 * SR)
            cur += int(0.25 * SR)
            if fq in (100.0, 500.0, 3000.0, 12000.0):
                dp_tbl[str(int(fq))] = gs
        print(f"  {box} quiet FR (dB): {fr}")
        print(f"  {box} dynamic_probe (gain dB): {dp_tbl}")
        for r in pk_tbl:
            print(f"  {box} pink {r['in_rms_dBFS']:3d} dBFS (in_pk={r['in_pk_dBFS']:+5.1f}) -> out_pk={r['out_pk_dBFS']:+5.1f} dBFS, gain={r['gain_dB']:+6.2f} dB")
        cf_out[box] = {"quiet_fr_dB": fr, "stepped_pink": pk_tbl, "dynamic_probe": dp_tbl}
    out["ControlFreak"] = cf_out

    with open(os.path.join(RES, "02_nonlinear_stages.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/02_nonlinear_stages.json")


if __name__ == "__main__":
    main()
