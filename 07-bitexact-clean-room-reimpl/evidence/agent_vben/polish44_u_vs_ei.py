import array
import ctypes
import math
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

    # 1. TEST ALC=0 AT amp = 0.5, 0.9, 1.0, 1.05, 1.07, 1.1, 1.2, 1.5, 2.0 (where |y8| crosses 1.0 and 1.2!)
    N = 12000
    print("=== 1. ALC=0 (p3=4,p5=4,p6=4, bs=48) across amp=0.5..2.0 (does |u|>1.0 fail even with ALC=0?!) ===")
    for amp in [0.5, 0.9, 1.0, 1.05, 1.07, 1.1, 1.2, 1.3, 1.5, 2.0]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0, nld_mode=1, alc_on=0)
        st = oracle.compare_f32(oo, pred)
        print(f"  amp={amp:4.2f} (max|y8|~{0.94*amp:.3f}): snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # 2. TEST ALC=1 WITH A 100 Hz SINE (amp=0.3 -> different peak alignment!) AND A CONSTANT-ENVELOPE BURST!
    print("\n=== 2. ALC=1 (p3=4,p5=4,p6=4, bs=48) across frequencies 30..150 Hz at amp=0.3 ===")
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    for freq in [30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 120.0]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(0.3 * math.sin(2.0 * math.pi * freq * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                      nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                      a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        st = oracle.compare_f32(oo, pred)
        print(f"  freq={freq:5.1f} Hz (amp=0.3): snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")


if __name__ == "__main__":
    main()
