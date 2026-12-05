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
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    N = 48000
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.299 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s[2 * i] = v; s[2 * i + 1] = v
    p0 = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                nld_mode=1, alc_on=1, alc_mode=0, div_mode=0,
                a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
    p2 = run_m3(s, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
    st = oracle.compare_f32(p0[28800:], p2[28800:])
    print(f"p0 vs p2 on amp=0.299 [.6:1s]: snr={st['snr_db']:.2f} dB, max_abs={st['max_abs']:.3e}")

    # WAIT A SECOND! Check p0 vs p2 on ALC=1 with ONLY u=y*(1/d) vs ONLY g=ei*(1/eo)!
    # AND check why p0 vs p2 differed by 4e-6!
    d = np.array(p0, dtype=np.float64) - np.array(p2, dtype=np.float64)
    for w in range(10):
        a, b = w * 4800, (w + 1) * 4800
        print(f"  t=[{w*0.1:.1f},{(w+1)*0.1:.1f}s]: max|p0-p2|={np.max(np.abs(d[a:b])):.3e}")

    # CHECK vvtanhf(0.8 * u) DIFFERENCE FOR 1-ULP PERTURBATION OF u!!
    lib_w = ctypes.CDLL(str(SCRATCH / "libwet_probe.dylib"))
    _f32p = ctypes.POINTER(ctypes.c_float)
    lib_w.apply_nld3_vvtanhf.argtypes = [_f32p, _f32p, ctypes.c_int]
    import struct
    us = array.array("f", [f32(-1.0 + 2.0 * i / 10000.0) for i in range(10001)])
    us1 = array.array("f", [struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", x))[0] + 1))[0] for x in us])
    y0 = array.array("f", [0.0]) * len(us); y1 = array.array("f", [0.0]) * len(us)
    lib_w.apply_nld3_vvtanhf((ctypes.c_float * len(us)).from_buffer(us), (ctypes.c_float * len(us)).from_buffer(y0), len(us))
    lib_w.apply_nld3_vvtanhf((ctypes.c_float * len(us)).from_buffer(us1), (ctypes.c_float * len(us)).from_buffer(y1), len(us))
    diffs = [abs(y1[i] - y0[i]) for i in range(len(us))]
    print(f"\nvvtanhf max sensitivity to +1 ULP in u: {max(diffs):.3e}")


if __name__ == "__main__":
    main()
