import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish31_wet_exact import run_m3


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    N = 48000
    print("=== 1. Fine amplitude sweep of 60 Hz sine (p3=4,p5=4,p6=4, bs=48, Mon=3, ALC=1) ===")
    for amp in [0.05, 0.055, 0.06, 0.07, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                      nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                      a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        o_np = np.array(oo, dtype=np.float64); p_np = np.array(pred, dtype=np.float64)
        e_np = o_np - p_np
        # Check gain ratio in [.1:.5s] and [.6:1s]!
        g1 = np.dot(e_np[4800:24000], p_np[4800:24000]) / np.dot(p_np[4800:24000], p_np[4800:24000])
        g2 = np.dot(e_np[28800:], p_np[28800:]) / np.dot(p_np[28800:], p_np[28800:])
        s1 = oracle.compare_f32(oo[4800:24000], pred[4800:24000])["snr_db"]
        s2 = oracle.compare_f32(oo[28800:], pred[28800:])["snr_db"]
        # Also check harmonic spectrum of e_np[28800:] for amp=0.3!
        print(f"  amp={amp:5.3f}: [.1:.5s]={s1:6.2f} dB (g={g1*1e6:+7.2f} ppm) | [.6:1s]={s2:6.2f} dB (g={g2*1e6:+7.2f} ppm)")

    # 2. Check the EXACT waveform & spectrum of (oo - pred) at [.6:1.0s] for amp=0.30 vs amp=0.20!
    print("\n=== 2. Inspect (oo - pred) at t=[0.6, 1.0s] for amp=0.30 (91.5 dB) vs amp=0.20 (115.7 dB)! ===")
    for amp in [0.20, 0.30]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                      nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                      a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        o_np = np.array(oo[28800:], dtype=np.float64); p_np = np.array(pred[28800:], dtype=np.float64)
        e_np = o_np - p_np
        S = np.fft.rfft(o_np); E = np.fft.rfft(e_np)
        freqs = np.fft.rfftfreq(len(o_np), 1.0 / 48000.0)
        print(f"  amp={amp}:")
        for h in [1, 2, 3, 4, 5, 6]:
            idx = np.argmin(np.abs(freqs - 60.0 * h))
            print(f"    {60*h:3d} Hz: |S|={abs(S[idx])/len(o_np)*2:.4e}, |E|={abs(E[idx])/len(o_np)*2:.4e}, E/S={20*np.log10(abs(E[idx])/max(abs(S[idx]),1e-15)):+6.2f} dB")
        # Also check peak of |e_np| vs time across 0.6..1.0s in 50ms chunks!
        chunks = [np.max(np.abs(e_np[k*2400:(k+1)*2400])) for k in range(8)]
        print(f"    max|e| per 50ms in [.6:1s]: {[f'{c:.2e}' for c in chunks]}")
        # Also check oo[:4800] vs pred[:4800] at amp=0.30!
        o0 = np.array(oo[:2400], dtype=np.float64); p0 = np.array(pred[:2400], dtype=np.float64)
        e0 = o0 - p0
        first_big = [n for n in range(len(e0)) if abs(e0[n]) > 1e-7]
        print(f"    first |e|>1e-7 sample (48k): {first_big[:5]} (t={first_big[0]/48.0:.2f} ms)" if first_big else "    no |e|>1e-7 in first 50ms")


if __name__ == "__main__":
    main()
