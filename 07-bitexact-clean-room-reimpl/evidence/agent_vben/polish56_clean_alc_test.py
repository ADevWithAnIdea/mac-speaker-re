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
    f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    N = 48000
    print("=== 1. Test fc=230 Hz (clean LR4_LP, no 120Hz limit cycle!) on amp=0.1, 0.2, 0.299, 0.300, 0.301, 0.5 ===")
    fc2 = 230.0
    lp4_230 = butt_lp_exact(fc2, 2) * 2
    hp8_230 = design_butt_hp_exact1(fc2, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    for amp in [0.05, 0.10, 0.20, 0.299, 0.300, 0.301, 0.50, 0.80]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, fc2),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(s, 48, lp4_230, hp8_230 + hp8_230 + lp8_2, lp8_2, ell, 1, 0, 0,
                      nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                      a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        print(f"  fc=230 amp={amp:5.3f}: [0:.5s]={oracle.compare_f32(oo[:24000], pred[:24000])['snr_db']:6.2f} | [.6:1s]={oracle.compare_f32(oo[28800:], pred[28800:])['snr_db']:6.2f} dB")

    print("\n=== 2. Check div_mode=0 vs 1 vs 2 on fc=119.65 amp=0.299, 0.300, 0.301 AND bass_sines ===")
    fc1 = 119.65323638916016
    lp4_120 = butt_lp_exact(fc1, 2) * 2
    hp8_120 = design_butt_hp_exact1(fc1, 2, 8000.0)
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    oo_bas = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, fc2),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    p_bas_230 = run_m3(x_bas, 48, lp4_230, hp8_230 + hp8_230 + lp8_2, lp8_2, ell, 1, 0, 0,
                       nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                       a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
    print(f"  bass_sines at fc=230 (p3=4,p5=4,p6=4, bs=48): snr={oracle.compare_f32(oo_bas, p_bas_230)['snr_db']:6.2f} dB, max_abs={oracle.compare_f32(oo_bas, p_bas_230)['max_abs']:.3e}")

    for amp in [0.299, 0.300]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        for dm in [0, 1, 2]:
            p = run_m3(s, 48, lp4_120, hp8_120 + hp8_120 + lp8_2, lp8_2, ell, 1, 0, 0,
                       nld_mode=1, alc_on=1, alc_mode=0, div_mode=dm,
                       a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
            print(f"  fc=120 amp={amp:.3f} div_mode={dm}: [0:.5s]={oracle.compare_f32(oo[:24000], p[:24000])['snr_db']:6.2f} | [.6:1s]={oracle.compare_f32(oo[28800:], p[28800:])['snr_db']:6.2f} dB")


if __name__ == "__main__":
    main()
