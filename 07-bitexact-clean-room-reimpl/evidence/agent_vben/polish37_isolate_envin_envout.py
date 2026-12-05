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

    # 1. QUIET 60 Hz sine (amp=0.005, 0.01, 0.02 -> env_in < 0.05, env_out < 0.05 -> ISOLATES env_in ONLY!)
    #    AND medium/loud (amp=0.05, 0.1, 0.3, 0.8)!
    print("=== 1. Amplitude sweep of 60 Hz sine (N=48000, p3=4,p5=4,p6=4, bs=48, Mon=3, ALC=1) ===")
    N = 48000
    for amp in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.6, 0.9]:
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
        st = oracle.compare_f32(oo, pred)
        st_early = oracle.compare_f32(oo[:4800], pred[:4800])
        st_mid = oracle.compare_f32(oo[4800:24000], pred[4800:24000])
        st_late = oracle.compare_f32(oo[24000:], pred[24000:])
        print(f"  amp={amp:5.3f}: full={st['snr_db']:6.2f} (max={st['max_abs']:.2e}) | [0:.1s]={st_early['snr_db']:6.2f} [.1:.5s]={st_mid['snr_db']:6.2f} [.5:1s]={st_late['snr_db']:6.2f} dB")

    # 2. Check TWO-STAGE ENVELOPE ON A PURE DC / STEP INPUT (amp=0.01, then amp=0.3)!
    #    Wait: DC is blocked by LR4_HP(119.65), so use a 100 Hz burst (0..0.2s ON, 0.2..1.0s OFF, or 0..0.1s amp=0.3, 0.1..1.0s amp=0.1)!
    #    ACTUALLY: check amp=0.005 (pure env_in!) at 10ms windows AND compare env_in(k) directly!
    print("\n=== 2. Zoom into amp=0.005 (ONLY env_in active! env_out << 0.05!) & amp=0.05 (BOTH active) ===")
    for amp in [0.005, 0.05, 0.3]:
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
        print(f"  amp={amp}:")
        for w in [0, 1, 2, 3, 4, 5, 10, 20, 48, 50, 52, 60, 80]:
            a, b = w * 480, (w + 1) * 480
            if b > N: continue
            st = oracle.compare_f32(oo[a:b], pred[a:b])
            print(f"    t=[{w*10:3d},{(w+1)*10:3d}ms]: snr={st['snr_db']:6.2f} dB max_abs={st['max_abs']:.2e}")


if __name__ == "__main__":
    main()
