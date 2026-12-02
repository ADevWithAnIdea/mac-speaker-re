#!/usr/bin/env python3
"""
Analyze latencies, quiet-vs-loud linearity, AUVolumeTaper, XTC, Tone3, and LSM
from isolated black-box captures. Saves raw JSON tables under results/.
"""
import json
import os
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
ISO = os.path.join(BASE, "isolated")
CAP = os.path.join(BASE, "captures")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
SR = 48000
IMP_IDX = 4800


def load_f32(path, ch):
    return np.fromfile(path, dtype=np.float32).reshape(-1, ch)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def main():
    summary = {}

    # 1. Exact latency & impulse linearity per isolated box
    boxes_ch = [
        ("Norm", 2), ("VirtBass", 2), ("Tone1", 2), ("XTC", 2), ("Tone2", 2),
        ("AUVolumeTaper", 2), ("Comp", 2), ("Tone3", 4),
        ("ControlFreakLF", 2), ("ControlFreakHF", 2), ("LSM", 4),
    ]
    print("=== 1. LATENCY & IMPULSE LINEARITY (-40 vs -6 dBFS) ===")
    lat_tbl = {}
    scale = 10.0 ** ((-6.0 - (-40.0)) / 20.0)
    for box, ch in boxes_ch:
        y40 = load_f32(os.path.join(ISO, f"{box}__impulse_LR_m40_v100.f32"), ch)
        y6 = load_f32(os.path.join(ISO, f"{box}__impulse_LR_m6_v100.f32"), ch)
        # First sample exceeding 1e-6 * peak and peak sample
        first_nonzero = []
        peak_lat = []
        peak_sign = []
        res_db = []
        for c in range(ch):
            pk_idx = int(np.argmax(np.abs(y40[:, c])))
            pk_val = float(y40[pk_idx, c])
            nz = np.where(np.abs(y40[:, c]) > 1e-6 * abs(pk_val))[0]
            fnz = int(nz[0]) - IMP_IDX if len(nz) else -999
            first_nonzero.append(fnz)
            peak_lat.append(pk_idx - IMP_IDX)
            peak_sign.append(int(np.sign(pk_val)))
            diff = y6[:, c] - y40[:, c] * scale
            r = 20.0 * np.log10((np.linalg.norm(diff) + 1e-15) / (np.linalg.norm(y6[:, c]) + 1e-15))
            res_db.append(round(float(r), 2))
        lat_tbl[box] = {
            "ch": ch,
            "first_nonzero_delay": first_nonzero,
            "peak_delay": peak_lat,
            "peak_sign": peak_sign,
            "m40_vs_m6_residual_dB": res_db,
        }
        print(f"  {box:16s} first_nz={first_nonzero}  peak_lat={peak_lat}  sign={peak_sign}  lin_res_dB={res_db}")
    summary["latency_and_impulse_linearity"] = lat_tbl

    # 2. AUVolumeTaper exact table
    print("\n=== 2. AUVolumeTaper EXACT GAIN CURVE ===")
    a40 = 10.0 ** (-40.0 / 20.0)
    taper_grid = []
    for i in range(17):
        y = load_f32(os.path.join(ISO, f"AUVolumeTaper__grid_{i:02d}.f32"), 2)
        g_lin = float(y[IMP_IDX, 0] / a40)
        g_db = float(20.0 * np.log10(max(abs(g_lin), 1e-12)))
        taper_grid.append({"idx": i, "mvsc": i / 16.0, "gain_lin": g_lin, "gain_dB": round(g_db, 5)})
    taper_dec = []
    for vi in range(11):
        y = load_f32(os.path.join(ISO, f"AUVolumeTaper__impulse_LR_m40_v{vi*10:03d}.f32"), 2)
        g_lin = float(y[IMP_IDX, 0] / a40)
        g_db = float(20.0 * np.log10(max(abs(g_lin), 1e-12)))
        taper_dec.append({"mvsc": vi / 10.0, "gain_lin": g_lin, "gain_dB": round(g_db, 5)})
        print(f"  mvsc={vi/10.0:.1f} -> {g_db:8.4f} dB (lin={g_lin:.6f})")
    print("  17-point grid (i/16):")
    for row in taper_grid:
        print(f"    [{row['idx']:2d}] mvsc={row['mvsc']:.6f} -> {row['gain_dB']:9.4f} dB")
    summary["AUVolumeTaper"] = {"grid17": taper_grid, "dec11": taper_dec}

    # 3. Tone1, Tone2, Tone3 mvsc dependence (quiet impulse)
    print("\n=== 3. Tone1 / Tone2 / Tone3 VOLUME DEPENDENCE (quiet -40 dBFS impulse) ===")
    vol_dep = {}
    for box, ch in [("Tone1", 2), ("Tone2", 2), ("Tone3", 4)]:
        y100 = load_f32(os.path.join(ISO, f"{box}__impulse_LR_m40_v100.f32"), ch)
        H100 = np.fft.rfft(y100[IMP_IDX:IMP_IDX+16384, 0])
        freqs = np.fft.rfftfreq(16384, 1.0 / SR)
        band = (freqs >= 30) & (freqs <= 20000)
        diffs = {}
        for vi in [0, 2, 5, 7, 10]:
            yv = load_f32(os.path.join(ISO, f"{box}__impulse_LR_m40_v{vi*10:03d}.f32"), ch)
            Hv = np.fft.rfft(yv[IMP_IDX:IMP_IDX+16384, 0])
            md = float(np.max(np.abs(db(Hv[band]) - db(H100[band]))))
            wf = float(20*np.log10((np.linalg.norm(yv - y100) + 1e-15)/(np.linalg.norm(y100) + 1e-15)))
            diffs[f"v{vi*10:03d}"] = {"max_mag_diff_dB": round(md, 4), "waveform_diff_dB": round(wf, 2)}
        vol_dep[box] = diffs
        print(f"  {box}: {diffs}")
    summary["tone_volume_dependence"] = vol_dep

    # 4. XTC exact 2x2 impulse response analysis
    print("\n=== 4. XTC 2x2 IMPULSE RESPONSE ANALYSIS ===")
    yL = load_f32(os.path.join(ISO, "XTC__impulse_L_m40_v100.f32"), 2) / a40
    yR = load_f32(os.path.join(ISO, "XTC__impulse_R_m40_v100.f32"), 2) / a40
    hLL = yL[IMP_IDX:IMP_IDX+4096, 0]
    hRL = yL[IMP_IDX:IMP_IDX+4096, 1]
    hLR = yR[IMP_IDX:IMP_IDX+4096, 0]
    hRR = yR[IMP_IDX:IMP_IDX+4096, 1]
    sym_diag = float(20*np.log10((np.linalg.norm(hLL - hRR) + 1e-15)/(np.linalg.norm(hLL) + 1e-15)))
    sym_cross = float(20*np.log10((np.linalg.norm(hLR - hRL) + 1e-15)/(np.linalg.norm(hLR) + 1e-15)))
    # Check effective support length (energy outside N samples)
    support = {}
    for N in [96, 128, 256, 512, 1024, 2048]:
        rem_d = np.linalg.norm(hLL[N:]) / np.linalg.norm(hLL)
        rem_c = np.linalg.norm(hRL[N:]) / np.linalg.norm(hRL)
        support[str(N)] = {"diag_tail_dB": round(float(db(rem_d)), 2), "cross_tail_dB": round(float(db(rem_c)), 2)}
    # Check sweep linearity of XTC
    sw35 = load_f32(os.path.join(ISO, "XTC__impulse_LR_m40_v100.f32"), 2)
    sw6 = load_f32(os.path.join(ISO, "XTC__impulse_LR_m6_v100.f32"), 2)
    # Frequency response of H_LL, H_RL, H_LL+H_RL (mono), H_LL-H_RL (side)
    HLL = np.fft.rfft(hLL, n=16384)
    HRL = np.fft.rfft(hRL, n=16384)
    f16 = np.fft.rfftfreq(16384, 1.0 / SR)
    xtc_pts = {}
    for fq in [100, 300, 500, 800, 1000, 1500, 2000, 3000, 4000, 6000, 9000, 12000, 16000]:
        bi = int(np.argmin(np.abs(f16 - fq)))
        xtc_pts[str(fq)] = {
            "H_LL_dB": round(float(db(HLL[bi])), 2),
            "H_RL_dB": round(float(db(HRL[bi])), 2),
            "mono_dB": round(float(db(HLL[bi] + HRL[bi])), 2),
            "side_dB": round(float(db(HLL[bi] - HRL[bi])), 2),
        }
    print(f"  Symmetry: H_LL vs H_RR = {sym_diag:.1f} dB, H_LR vs H_RL = {sym_cross:.1f} dB")
    print(f"  Support tail energy: {support}")
    print(f"  Freq response (Hz -> diag / cross / mono / side dB):")
    for fq, vals in xtc_pts.items():
        print(f"    {int(fq):5d} Hz: LL={vals['H_LL_dB']:6.2f}  RL={vals['H_RL_dB']:6.2f}  M={vals['mono_dB']:6.2f}  S={vals['side_dB']:6.2f}")
    summary["XTC"] = {"sym_diag_dB": sym_diag, "sym_cross_dB": sym_cross, "support_tail": support, "freq_points": xtc_pts}
    # Save exact extracted XTC impulse responses for clean-room FIR reconstruction
    np.savez(os.path.join(RES, "xtc_ir.npz"), hLL=hLL, hRL=hRL, hLR=hLR, hRR=hRR)

    # 5. Tone3 4-channel impulse response analysis
    print("\n=== 5. Tone3 4-CHANNEL CROSSOVER & PER-DRIVER EQ ===")
    t3 = load_f32(os.path.join(ISO, "Tone3__impulse_LR_m40_v100.f32"), 4) / a40
    h_t3 = t3[IMP_IDX:IMP_IDX+16384, :]
    Ht3 = np.fft.rfft(h_t3, axis=0)
    t3_pts = {}
    for fq in [50, 100, 200, 360, 555, 918, 1124, 1788, 2500, 3000, 4000, 6000, 7700, 12368, 16000]:
        bi = int(np.argmin(np.abs(f16 - fq)))
        t3_pts[str(fq)] = [round(float(db(Ht3[bi, c])), 2) for c in range(4)]
        print(f"    {fq:5d} Hz: LW={t3_pts[str(fq)][0]:6.2f}  RW={t3_pts[str(fq)][1]:6.2f}  LT={t3_pts[str(fq)][2]:6.2f}  RT={t3_pts[str(fq)][3]:6.2f}")
    # Check LW vs RW difference and LT vs RT difference
    diff_W = db(Ht3[:, 1]) - db(Ht3[:, 0])
    diff_T = db(Ht3[:, 3]) - db(Ht3[:, 2])
    b_w = (f16 >= 50) & (f16 <= 5000)
    b_t = (f16 >= 1000) & (f16 <= 20000)
    idx_rw = np.where(b_w)[0][np.argmin(diff_W[b_w])]
    print(f"  RW - LW min: {diff_W[idx_rw]:.3f} dB at {f16[idx_rw]:.1f} Hz")
    print(f"  LT vs RT max abs diff (1-20 kHz): {np.max(np.abs(diff_T[b_t])):.6f} dB")
    # Check phase sign at low freq (100 Hz) for LW/RW and high freq (5 kHz) for LT/RT
    b100 = int(np.argmin(np.abs(f16 - 100)))
    b5k = int(np.argmin(np.abs(f16 - 5000)))
    print(f"  Phase at 100 Hz (deg): LW={np.degrees(np.angle(Ht3[b100,0])):.1f}, RW={np.degrees(np.angle(Ht3[b100,1])):.1f}")
    print(f"  Phase at 5 kHz (deg):  LT={np.degrees(np.angle(Ht3[b5k,2])):.1f}, RT={np.degrees(np.angle(Ht3[b5k,3])):.1f}")
    summary["Tone3"] = {
        "freq_points": t3_pts,
        "RW_minus_LW_min_dB": round(float(diff_W[idx_rw]), 4),
        "RW_minus_LW_min_Hz": round(float(f16[idx_rw]), 2),
        "LT_vs_RT_max_diff_dB": float(np.max(np.abs(diff_T[b_t]))),
    }
    np.savez(os.path.join(RES, "tone3_ir.npz"), h=h_t3)

    # 6. LSM 4-channel fixed transfer function + protection comparison
    print("\n=== 6. LSM FIXED RESPONSE (Poff) & PROTECTION (Pdef) ===")
    lsm = load_f32(os.path.join(ISO, "LSM__impulse_LR_m40_v100.f32"), 4) / a40
    # Delay is 352 samples
    h_lsm = lsm[IMP_IDX+352:IMP_IDX+352+16384, :]
    Hlsm = np.fft.rfft(h_lsm, axis=0)
    lsm_pts = {}
    for fq in [30, 50, 100, 200, 300, 400, 480, 500, 521, 600, 800, 1000, 2000, 5000, 10000]:
        bi = int(np.argmin(np.abs(f16 - fq)))
        lsm_pts[str(fq)] = [round(float(db(Hlsm[bi, c])), 3) for c in range(4)]
        print(f"    {fq:5d} Hz: LW={lsm_pts[str(fq)][0]:7.3f}  RW={lsm_pts[str(fq)][1]:7.3f}  LT={lsm_pts[str(fq)][2]:7.3f}  RT={lsm_pts[str(fq)][3]:7.3f}")
    # Verify exact delay on tweeters (should be pure 352-sample delta!)
    lt_peak = float(h_lsm[0, 2])
    lt_err = float(np.linalg.norm(h_lsm[1:, 2]))
    print(f"  Tweeter LT at lag 352: h[0]={lt_peak:.8f}, tail_norm={lt_err:.2e}")
    # Check LW vs RW identical?
    lw_rw_diff = float(20*np.log10((np.linalg.norm(h_lsm[:,0] - h_lsm[:,1]) + 1e-15)/np.linalg.norm(h_lsm[:,0])))
    print(f"  LSM LW vs RW diff: {lw_rw_diff:.2f} dB")

    # Compare LSM Poff vs Pdef on full-graph realistic clips and stepped_pink
    prot_cmp = {}
    for clip in ["stepped_pink", "sweep_m6", "speech", "system_sounds", "music_synth"]:
        for vtag in ["v050", "v100"]:
            p_off = load_f32(os.path.join(CAP, f"{clip}_{vtag}_Poff", "10_LSM.f32"), 4)
            p_def = load_f32(os.path.join(CAP, f"{clip}_{vtag}_Pdef", "10_LSM.f32"), 4)
            rms_off = np.sqrt(np.mean(p_off**2, axis=0))
            rms_def = np.sqrt(np.mean(p_def**2, axis=0))
            diff_rms = [round(float(db(rms_def[c]/max(rms_off[c],1e-12))), 3) for c in range(4)]
            # Max 100ms window reduction
            win = 4800
            nw = len(p_off) // win
            w_off = np.sqrt(np.mean(p_off[:nw*win].reshape(nw, win, 4)**2, axis=1))
            w_def = np.sqrt(np.mean(p_def[:nw*win].reshape(nw, win, 4)**2, axis=1))
            mask = w_off > 1e-4
            max_red = []
            for c in range(4):
                if np.any(mask[:, c]):
                    r = db(w_def[mask[:, c], c] / w_off[mask[:, c], c])
                    max_red.append(round(float(np.min(r)), 3))
                else:
                    max_red.append(0.0)
            prot_cmp[f"{clip}_{vtag}"] = {"rms_diff_dB": diff_rms, "max_100ms_reduction_dB": max_red}
            print(f"  Pdef vs Poff {clip:14s} {vtag}: rms_diff={diff_rms}  max_100ms_red={max_red}")

    summary["LSM"] = {
        "freq_points": lsm_pts,
        "tweeter_delta_h0": lt_peak,
        "tweeter_tail_norm": lt_err,
        "lw_vs_rw_diff_dB": lw_rw_diff,
        "protection_comparison": prot_cmp,
    }
    np.savez(os.path.join(RES, "lsm_ir.npz"), h=h_lsm)

    with open(os.path.join(RES, "01_linear_stages.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results/01_linear_stages.json")


if __name__ == "__main__":
    main()
