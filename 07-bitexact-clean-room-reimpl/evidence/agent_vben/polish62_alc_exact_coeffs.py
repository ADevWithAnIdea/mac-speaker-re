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
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish40_alc_1ulp_crack import lib_cr, flat_f32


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
    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    sigs = {}
    for amp in [0.299, 0.300, 0.301, 0.202]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        sigs[amp] = (s, oo)

    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    oo_bas = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]

    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    ba_d = f32(math.exp(-2.5)); aa_d = f32(1.0 - math.exp(-2.5))
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    br_d = f32(math.exp(-1.0 / 4000.0)); ar_d = f32(1.0 - math.exp(-1.0 / 4000.0))
    # Also check 1/4000 = 0.00025f, and 1 - 1/4000, and expf(-1.0f / (0.5f * 8000.0f))
    ar_lin = f32(1.0 / 4000.0); br_lin = f32(1.0 - ar_lin)
    print(f"aa_f={f32hex(aa_f)} aa_d={f32hex(aa_d)} | ba_f={f32hex(ba_f)} ba_d={f32hex(ba_d)}")
    print(f"ar_f={f32hex(ar_f)} ar_d={f32hex(ar_d)} ar_lin={f32hex(ar_lin)} | br_f={f32hex(br_f)} br_d={f32hex(br_d)}")

    print("\n=== Sweep (a_rel, b_rel) x fmode (0..7) on 0.299, 0.300, 0.301, 0.202, bass (div_mode=2) ===")
    for cname, aa, ba, ar, br in [
        ("f32_expf", aa_f, ba_f, ar_f, br_f),
        ("f64->f32", aa_d, ba_d, ar_d, br_d),
        ("ar_1/4k ", aa_f, ba_f, ar_lin, br_lin),
        ("ar_f+br_d", aa_f, ba_f, ar_d, br_f),
    ]:
        for fm in [0, 1, 2, 3, 4, 5, 6, 7]:
            res = []
            for amp in [0.299, 0.300, 0.301, 0.202]:
                s, oo = sigs[amp]
                out = array.array("f", [0.0]) * N
                lib_cr.run_crack(
                    (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
                    (ctypes.c_float * len(fl)).from_buffer(fl), 2,
                    (ctypes.c_float * len(fpr)).from_buffer(fpr), 3,
                    (ctypes.c_float * len(fpo)).from_buffer(fpo), 1,
                    (ctypes.c_float * len(fel)).from_buffer(fel), 4,
                    1, 0, 0, aa, ba, ar, br, 0.0, 0.0, 0.0, 0.0,
                    4001, 0.9, 0.001, 0.05, fm, 0, 2,
                )
                res.append(oracle.compare_f32(oo[28800:], out[28800:])["snr_db"])
            out_b = array.array("f", [0.0]) * (len(x_bas) // 2)
            lib_cr.run_crack(
                (ctypes.c_float * len(x_bas)).from_buffer(x_bas), (ctypes.c_float * (len(x_bas)//2)).from_buffer(out_b), len(x_bas)//2, 48,
                (ctypes.c_float * len(fl)).from_buffer(fl), 2,
                (ctypes.c_float * len(fpr)).from_buffer(fpr), 3,
                (ctypes.c_float * len(fpo)).from_buffer(fpo), 1,
                (ctypes.c_float * len(fel)).from_buffer(fel), 4,
                1, 0, 0, aa, ba, ar, br, 0.0, 0.0, 0.0, 0.0,
                4001, 0.9, 0.001, 0.05, fm, 0, 2,
            )
            sb = oracle.compare_f32(oo_bas, out_b)["snr_db"]
            if max(res[1], sb) > 95.0 or (cname in ("f32_expf", "f64->f32") and fm in (0, 3, 5)):
                print(f"  {cname:9s} fm={fm} | 0.299:{res[0]:6.2f} 0.300:{res[1]:6.2f} 0.301:{res[2]:6.2f} 0.202:{res[3]:6.2f} | bass:{sb:6.2f}")


if __name__ == "__main__":
    main()
