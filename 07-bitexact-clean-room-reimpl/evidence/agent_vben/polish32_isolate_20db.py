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
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish31_wet_exact import run_m3


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]

    N = 12000
    s60 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.4 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s60[2 * i] = v; s60[2 * i + 1] = v
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]

    print("=== 1. Toggle p3, p5, p6 individually on Mon=3, ALC=0 (bs=48 AND bs=512) ===")
    for p3, p5, p6 in [(4, 4, 4), (8, 4, 4), (4, 6, 4), (4, 4, 6), (8, 6, 6)]:
        lp48 = butt_lp_exact(fc, p3 // 2) * 2
        oh5 = p5 // 2; oh6 = p6 // 2
        hp8 = design_butt_hp_exact1(fc, oh6, 8000.0, exact_1st=True)
        lp8 = design_butt_lp_exact1(f_hi, oh5, 8000.0, exact_1st=True)
        pre_pol = -1 if (oh6 % 2 == 1) else 1
        pre_dly = 1 if (oh6 % 2 == 1) else 0
        post_dly = 1 if (oh5 % 2 == 1) else 0
        out_str = []
        for tag, sig, bs in [("60Hz_b48", s60, 48), ("60Hz_b512", s60, 512), ("bas_b48", x_bas, 48), ("bas_b512", x_bas, 512)]:
            oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0),
                ("VirtBass", 3, float(p3)), ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
            ]), 2)[0]
            pred = run_m3(sig, bs, lp48, hp8 + hp8 + lp8, lp8, ell, pre_pol, pre_dly, post_dly, nld_mode=1, alc_on=0)
            st = oracle.compare_f32(oo, pred)
            out_str.append(f"{tag}:{st['snr_db']:6.2f}")
        print(f"  p3={p3} p5={p5} p6={p6} | " + " | ".join(out_str))

    # 2. Check Butt1 exact a1 at 8 kHz for fc=119.6532 (p6=6) and f_hi=374.9813 (p5=6)!
    #    Test ALL possible 1st-order formulas for a1 & b0 (tanf vs tan, sinf/cosf, bilinear)!
    print("\n=== 2. Check Butt1_HP (p6=6, fc=119.65) and Butt1_LP (p5=6, f_hi=374.98) at 8 kHz (bs=48, 60Hz & bas) ===")
    oo_p6 = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 6.0),
    ]), 2)[0]
    oo_p5 = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 6.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)

    def step_ulp(x, delta):
        i = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
        if i < 0: i = -0x80000000 - i
        i += delta
        if i < 0: i = -0x80000000 - i
        return struct.unpack("<f", struct.pack("<i", i))[0]

    # Sweep da1 in [-3..+3] and db0 in [-3..+3] for Butt1_HP (p6=6) and Butt1_LP (p5=6)
    hp8_3 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=True)
    lp8_3 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=True)
    print(f"  Butt1_HP base: b0={f32hex(hp8_3[1][0])}, a1={f32hex(hp8_3[1][3])}")
    for da1 in range(-3, 4):
        a1 = step_ulp(hp8_3[1][3], da1)
        b0 = f32(f32(1.0 - a1) * 0.5)
        h_c = [hp8_3[0], (b0, f32(-b0), f32(0.0), a1, f32(0.0))]
        pred = run_m3(x_bas, 48, lp4_48, h_c + h_c + lp8_2, lp8_2, ell, -1, 1, 0, nld_mode=1, alc_on=0)
        st = oracle.compare_f32(oo_p6, pred)
        print(f"    p6=6 da1={da1:+2d} (a1={f32hex(a1)}, b0={f32hex(b0)}): bas_b48={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    print(f"  Butt1_LP base: b0={f32hex(lp8_3[1][0])}, a1={f32hex(lp8_3[1][3])}")
    for da1 in range(-3, 4):
        a1 = step_ulp(lp8_3[1][3], da1)
        b0 = f32(f32(1.0 + a1) * 0.5)
        l_c = [lp8_3[0], (b0, b0, f32(0.0), a1, f32(0.0))]
        pred = run_m3(x_bas, 48, lp4_48, hp8_2 + hp8_2 + l_c, l_c, ell, 1, 0, 1, nld_mode=1, alc_on=0)
        st = oracle.compare_f32(oo_p5, pred)
        print(f"    p5=6 da1={da1:+2d} (a1={f32hex(a1)}, b0={f32hex(b0)}): bas_b48={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")


if __name__ == "__main__":
    main()
