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
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish31_wet_exact import run_m3

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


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
    print("=== Compare Monitor=2, Monitor=3 ALC=0, and Monitor=3 ALC=1 at amp=0.299, 0.300, 0.301 (bs=48) ===")
    for amp in [0.200, 0.299, 0.300, 0.301]:
        s = array.array("f", [0.0] * (N * 2))
        xm = array.array("f", [0.0] * N)
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
        # Mon=2
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        yl = run_t3(lib_bq, lp4_48, xm, 48)
        up = array.array("f", [0.0]) * N
        for k in range(0, N, 6): up[k] = f32(6.0 * yl[k])
        p_m2 = run_t3(lib_bq, ell, up, 48)
        # Mon=3 ALC=0
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        p_m3_0 = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0, nld_mode=1, alc_on=0)
        # Mon=3 ALC=1
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        p_m3_1 = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                        nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                        a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        print(
            f"  amp={amp:.3f}: Mon2[.6:1s]={oracle.compare_f32(m2[28800:], p_m2[28800:])['snr_db']:6.2f} | "
            f"ALC0[.6:1s]={oracle.compare_f32(m3_0[28800:], p_m3_0[28800:])['snr_db']:6.2f} | "
            f"ALC1[.6:1s]={oracle.compare_f32(m3_1[28800:], p_m3_1[28800:])['snr_db']:6.2f} dB"
        )


if __name__ == "__main__":
    main()
