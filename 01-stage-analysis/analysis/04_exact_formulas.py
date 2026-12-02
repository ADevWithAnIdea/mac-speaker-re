#!/usr/bin/env python3
"""
Verify exact analytical DSP formulas against captured black-box data:
  1. Tone1, Tone2 (across mvsc=0..1), Tone3 exact biquad filter bank fit
  2. ControlFreakLF/HF exact static saturator y(x) + oversampling FIR + DeEsser
  3. Comp exact 4-band crossover (LR4) & full static gain curves
  4. VirtBass exact NLD waveform identification & dry/wet filter fits
"""
import json
import os
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
ISO = os.path.join(BASE, "isolated")
DEEP = os.path.join(BASE, "probes_deep")
RES = os.path.join(BASE, "results")
SR = 48000
IMP_IDX = 4800


def load_f32(path, ch=2):
    return np.fromfile(path, dtype=np.float32).reshape(-1, ch)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def biquad_freqz(b, a, freqs, sr=SR):
    w = 2.0 * np.pi * freqs / sr
    ejw = np.exp(-1j * w)
    ej2w = ejw * ejw
    return (b[0] + b[1] * ejw + b[2] * ej2w) / (a[0] + a[1] * ejw + a[2] * ej2w)


def rbj_peaking(f0, gain_db, Q, sr=SR):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    c = np.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * c
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * c
    a2 = 1.0 - alpha / A
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def rbj_lowshelf(f0, gain_db, Q=0.70710678, sr=SR):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    c = np.cos(w0)
    s = np.sin(w0)
    alpha = s / (2.0 * Q)
    sqA = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) - (A - 1) * c + sqA)
    b1 = 2 * A * ((A - 1) - (A + 1) * c)
    b2 = A * ((A + 1) - (A - 1) * c - sqA)
    a0 = (A + 1) + (A - 1) * c + sqA
    a1 = -2 * ((A - 1) + (A + 1) * c)
    a2 = (A + 1) + (A - 1) * c - sqA
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def rbj_highshelf(f0, gain_db, Q=0.70710678, sr=SR):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    c = np.cos(w0)
    s = np.sin(w0)
    alpha = s / (2.0 * Q)
    sqA = 2.0 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) + (A - 1) * c + sqA)
    b1 = -2 * A * ((A - 1) + (A + 1) * c)
    b2 = A * ((A + 1) + (A - 1) * c - sqA)
    a0 = (A + 1) - (A - 1) * c + sqA
    a1 = 2 * ((A - 1) - (A + 1) * c)
    a2 = (A + 1) - (A - 1) * c - sqA
    return [b0/a0, b1/a0, b2/a0], [1.0, a1/a0, a2/a0]


def butter_sos(fc, order, btype="low", sr=SR):
    """Exact bilinear Butterworth SOS of integer order N."""
    K = np.tan(np.pi * fc / sr)
    sos = []
    N = int(round(order))
    if N % 2 == 1:
        # 1st-order section
        if btype == "low":
            b0 = K / (1.0 + K); b1 = b0; a1 = (K - 1.0) / (1.0 + K)
        else:
            b0 = 1.0 / (1.0 + K); b1 = -b0; a1 = (K - 1.0) / (1.0 + K)
        sos.append(([b0, b1, 0.0], [1.0, a1, 0.0]))
    for k in range(N // 2):
        # Pole angle for pairs
        theta = np.pi * (2 * k + 1 + (N % 2)) / (2 * N)
        # Standard Butterworth angles: pi*(2k + N + 1)/(2N) -> real part = -sin((2k+1)*pi/(2N))
        alpha_p = 2.0 * np.sin((2 * k + 1) * np.pi / (2 * N))
        K2 = K * K
        norm = 1.0 / (1.0 + alpha_p * K + K2)
        if btype == "low":
            b = [K2 * norm, 2.0 * K2 * norm, K2 * norm]
        else:
            b = [norm, -2.0 * norm, norm]
        a = [1.0, 2.0 * (K2 - 1.0) * norm, (1.0 - alpha_p * K + K2) * norm]
        sos.append((b, a))
    return sos


def parse_tone_slots(box_name):
    """Parse active slots (state & 2 != 0) from introspect_summary.txt."""
    with open(os.path.join(BASE, "introspect_summary.txt")) as f:
        lines = f.readlines()
    in_box = False
    slots = []
    for l in lines:
        if l.startswith("BOX: "):
            in_box = (l.split()[1] == box_name)
        elif in_box and l.strip().startswith("Slot "):
            parts = l.split(":")[1].strip().split()
            d = {}
            for p in parts:
                k, v = p.split("=")
                d[k] = float(v)
            slots.append(d)
    return slots


def eval_tone_static(slots, freqs, ch_idx, flag_bit=2):
    """Evaluate static Tone transfer function for channel ch_idx."""
    H = np.ones_like(freqs, dtype=np.complex128)
    for s in slots:
        st = int(s["state"])
        if not (st & flag_bit):
            continue
        mask = int(s["chMask"])
        if not (mask & (1 << ch_idx)):
            continue
        tp = int(s["type"])
        g = s["gain"]
        f0 = s["f0"]
        Q = s["Q"]
        order = s["order"]
        if tp == 1:  # peaking
            b, a = rbj_peaking(f0, g, Q)
            H *= biquad_freqz(b, a, freqs)
        elif tp == 3:  # LP Butterworth
            for b, a in butter_sos(f0, order, "low"):
                H *= biquad_freqz(b, a, freqs)
        elif tp == 4:  # HP Butterworth
            for b, a in butter_sos(f0, order, "high"):
                H *= biquad_freqz(b, a, freqs)
        elif tp == 2:  # low-shelf
            b, a = rbj_lowshelf(f0, g, 0.70710678)
            H *= biquad_freqz(b, a, freqs)
        elif tp == 9:  # high-shelf or gain?
            if f0 <= 25.0:
                # Check if high-shelf at 20 Hz = broadband gain!
                b, a = rbj_highshelf(f0, g, 0.70710678)
                H *= biquad_freqz(b, a, freqs)
            else:
                b, a = rbj_highshelf(f0, g, Q if 0.1 < Q < 10 else 0.70710678)
                H *= biquad_freqz(b, a, freqs)
        elif tp == 0:  # plateau? (f0, Q=f1, order=f2, thresh=f3 -> band plateau!)
            # We'll measure exact residual to identify type 0!
            pass
    return H


def main():
    a40 = 10.0 ** (-40.0 / 20.0)
    freqs = np.fft.rfftfreq(16384, 1.0 / SR)
    band = (freqs >= 30.0) & (freqs <= 20000.0)

    # 1. TONE1 STATIC FIT
    print("=== 1. TONE1 STATIC FIT ===")
    s1 = parse_tone_slots("Tone1")
    y1 = load_f32(os.path.join(ISO, "Tone1__impulse_LR_m40_v100.f32"), 2)[IMP_IDX:IMP_IDX+16384, 0] / a40
    H1_meas = np.fft.rfft(y1)
    H1_mod = eval_tone_static(s1, freqs, 0, flag_bit=2)
    err1 = db(H1_meas[band]) - db(H1_mod[band])
    print(f"  Tone1 static (90Hz 3rd-order Butter HP): max_err={np.max(np.abs(err1)):.4f} dB, rms_err={np.sqrt(np.mean(err1**2)):.4f} dB")
    # Print where the max error is!
    idx_e = np.where(band)[0][np.argmax(np.abs(err1))]
    print(f"    max err at {freqs[idx_e]:.1f} Hz: meas={db(H1_meas[idx_e]):+.4f} dB, mod={db(H1_mod[idx_e]):+.4f} dB")

    # 2. TONE3 STATIC FIT (test flag_bit=2 vs flag_bit=1, and inspect residual for type 0/2/9)
    print("\n=== 2. TONE3 STATIC FIT (identifying state bit & types 0, 2, 9) ===")
    s3 = parse_tone_slots("Tone3")
    y3 = load_f32(os.path.join(ISO, "Tone3__impulse_LR_m40_v100.f32"), 4)[IMP_IDX:IMP_IDX+16384, :] / a40
    H3_meas = np.fft.rfft(y3, axis=0)
    for fb in [2, 1]:
        errs = []
        for c in range(4):
            Hm = eval_tone_static(s3, freqs, c, flag_bit=fb)
            # Only evaluate where magnitude > -40 dB
            bm = band & (db(H3_meas[:, c]) > -40.0)
            e = db(H3_meas[bm, c]) - db(Hm[bm])
            errs.append(round(float(np.max(np.abs(e))), 3))
        print(f"  Tone3 (flag_bit={fb}, without type=0): max |err| per ch [LW,RW,LT,RT] = {errs} dB")
    # Inspect residual on LW (ch0) and LT (ch2) for flag_bit=2!
    for cname, c in [("LW", 0), ("RW", 1), ("LT", 2)]:
        Hm = eval_tone_static(s3, freqs, c, flag_bit=2)
        print(f"  Tone3 {cname} meas - model (dB) at key freqs:")
        pts = {}
        for fq in [50, 100, 200, 500, 744, 918, 1200, 1540, 1842, 2053, 2500, 4000, 6000, 10000, 16000]:
            bi = int(np.argmin(np.abs(freqs - fq)))
            if db(H3_meas[bi, c]) > -45.0:
                pts[str(fq)] = round(float(db(H3_meas[bi, c]) - db(Hm[bi])), 3)
        print("   ", pts)

    # 3. CONTROLFREAK EXACT SATURATOR WAVESHAPER (fixing latency: 0 for LF sat-only, 24 for HF sat-only!)
    print("\n=== 3. CONTROLFREAK EXACT WAVESHAPER y(x) ===")
    t_ramp = np.linspace(-2.0, 2.0, SR, dtype=np.float64)
    for box in ["ControlFreakLF", "ControlFreakHF"]:
        y_imp = load_f32(os.path.join(DEEP, f"{box}_satonly_imp.f32"), 2)[IMP_IDX:IMP_IDX+128, 0]
        sat_lat = int(np.argmax(np.abs(y_imp)))
        y_sat = load_f32(os.path.join(DEEP, f"{box}_satonly_ramp.f32"), 2)[:, 0].astype(np.float64)
        print(f"  {box} sat-only latency = {sat_lat} samples")
        # Check y(x) / x for positive and negative x (odd symmetry?)
        vals = {}
        for xv in [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8]:
            idx = int(np.argmin(np.abs(t_ramp - xv)))
            idx_n = int(np.argmin(np.abs(t_ramp - (-xv))))
            yp = y_sat[idx + sat_lat]
            yn = y_sat[idx_n + sat_lat]
            vals[xv] = (round(yp, 6), round(yp / t_ramp[idx], 6), round(yp + yn, 6))
        for xv, (yp, ratio, asym) in vals.items():
            print(f"    x={xv:5.3f}: y={yp:9.6f}  y/x={ratio:8.6f} ({db(ratio):+6.3f} dB)  y(x)+y(-x)={asym:+.2e}")

    # 4. COMP FULL CURVES & CROSSOVER ORDER CHECK
    print("\n=== 4. COMP FULL 16-POINT CURVES & LR4 CROSSOVER CHECK ===")
    with open(os.path.join(RES, "03_deep_id.json")) as f:
        d3 = json.load(f)
    for k, rows in d3["Comp_deep"]["curves"].items():
        s = " ".join(f"{r['in_rms_dBFS']:3d}:{r['gain_dB']:+5.2f}" for r in rows)
        print(f"  {k:12s} | {s}")

    # Check if Comp 4-band crossover matches 4th-order Linkwitz-Riley (two cascaded 2nd-order Butter)!
    cb = np.load(os.path.join(RES, "comp_band_irs.npz"))
    b_irs = [cb["b0"], cb["b1"], cb["b2"], cb["b3"]]
    Hcb = [np.fft.rfft(b) for b in b_irs]
    # Check band magnitudes at the 3 crossover frequencies (200, 1102.79, 7982.11 Hz) relative to passband gain!
    # Passband gains: B0=+6.7, B1=+6.05, B2=+5.0, B3=+3.0 dB
    pb = [6.7, 6.05, 5.0, 3.0]
    for ci, fc in enumerate([200.0, 1102.79, 7982.11]):
        bi = int(np.argmin(np.abs(freqs - fc)))
        gL = float(db(Hcb[ci][bi])) - pb[ci]
        gH = float(db(Hcb[ci+1][bi])) - pb[ci+1]
        ph_diff = float(np.degrees(np.angle(Hcb[ci+1][bi]) - np.angle(Hcb[ci][bi])) % 360.0)
        print(f"  Xover {ci} ({fc:7.2f} Hz): rel_mag B{ci}={gL:+.2f} dB, B{ci+1}={gH:+.2f} dB, phase_diff={ph_diff:.1f} deg")

    # 5. VIRT_BASS EXACT NLD WAVEFORM INSPECTION (at 60 Hz, -12 dBFS wet-only)
    print("\n=== 5. VIRT_BASS EXACT HARMONIC RATIOS & PHASES (WET-ONLY 60 Hz) ===")
    y_wet60 = load_f32(os.path.join(DEEP, "vb_wet_60.f32"), 2)[:, 0]
    # Look at -12 dBFS step (index 8 in -60..0 step 6: 0.2 + 8*1.0 = 8.2s)
    s0 = int((0.2 + 8.0 + 0.4) * SR)
    N = int(0.5 * SR)  # 30 cycles of 60 Hz
    seg = y_wet60[s0:s0+N]
    Y = np.fft.rfft(seg) / (N / 2)
    for h in [1, 2, 3, 4, 5, 6, 7, 9]:
        b = 30 * h
        print(f"  {h}f ({60*h:3d} Hz): mag={db(Y[b]):+7.2f} dBFS  rel_to_3f={db(Y[b]/Y[90]):+7.2f} dB  phase={np.degrees(np.angle(Y[b])):+7.1f} deg")


if __name__ == "__main__":
    main()
