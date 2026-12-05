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
from polish59_ulp_invd import lib_iu, flat_f32


def step_ulp(x, delta):
    i = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
    if i < 0: i = -0x80000000 - i
    i += delta
    if i < 0: i = -0x80000000 - i
    return struct.unpack("<f", struct.pack("<i", i))[0]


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
    fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    # Compare butt_lp_exact(fc, 2) vs design_butt_lp_exact1(fc, 2, 48000.0) vs f64 bilinear!
    lp_f32 = design_butt_lp_exact1(fc, 2, 48000.0)[0]
    lp_ex = lp4_48[0]
    print("butt_lp_exact(119.65, 2)     :", [f32hex(v) for v in lp_ex])
    print("design_butt_lp_f32(119.65, 2):", [f32hex(v) for v in lp_f32])

    # Also compare on LR8_LP (p3=8)!
    lp8_ex = butt_lp_exact(fc, 4)
    lp8_f32 = design_butt_lp_exact1(fc, 4, 48000.0)
    for j in range(2):
        print(f"LR8 sec[{j}] exact: {[f32hex(v) for v in lp8_ex[j]]}")
        print(f"LR8 sec[{j}] f32  : {[f32hex(v) for v in lp8_f32[j]]}")

    # Test ALL (db0, da1, da2) in [-2..2]^3 on LR4_LP(119.65) for amp=0.299, 0.300, 0.301, 0.202!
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

    print("\n=== Sweep (db0, da1, da2) in [-2..2] on LR4_LP(119.65) (and check f32 vs exact!) ===")
    b0, b1, b2, a1, a2 = lp_ex
    best = (0.0, None)
    for db0 in range(-2, 3):
        for da1 in range(-2, 3):
            for da2 in range(-2, 3):
                if abs(da1 + da2) > 2:
                    continue
                nb0 = step_ulp(b0, db0); na1 = step_ulp(a1, da1); na2 = step_ulp(a2, da2)
                fl = flat_f32([(nb0, f32(2.0 * nb0), nb0, na1, na2)] * 2)
                snrs = []
                for amp in [0.299, 0.300, 0.301, 0.202]:
                    s, oo = sigs[amp]
                    out = array.array("f", [0.0]) * N
                    lib_iu.run_invd_ulp(
                        (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
                        (ctypes.c_float * len(fl)).from_buffer(fl), 2,
                        (ctypes.c_float * len(fpr)).from_buffer(fpr), 3,
                        (ctypes.c_float * len(fpo)).from_buffer(fpo), 1,
                        (ctypes.c_float * len(fel)).from_buffer(fel), 4,
                        aa_f, ar_f, 0, 0,
                    )
                    snrs.append(oracle.compare_f32(oo[28800:], out[28800:])["snr_db"])
                avg = sum(snrs) / len(snrs)
                if avg > best[0] or (db0 == 0 and da1 == 0 and da2 == 0):
                    if avg > best[0]: best = (avg, (db0, da1, da2), snrs)
                    print(f"  (db0={db0:+d}, da1={da1:+d}, da2={da2:+d}): avg={avg:6.2f} | {[round(x, 2) for x in snrs]}")

    # ALSO test (db0, da1, da2) on LR4_HP(119.65 @ 8kHz)!!
    print("\n=== Sweep (db0, da1, da2) on Butt2_HP(119.65 @ 8kHz)! ===")
    fl_base = flat_f32(lp4_48)
    hb0, hb1, hb2, ha1, ha2 = hp8_2[0]
    print("  Butt2_HP(119.65 @ 8k) base:", [f32hex(v) for v in hp8_2[0]])
    for db0 in range(-2, 3):
        for da1 in range(-2, 3):
            for da2 in range(-2, 3):
                if abs(da1 + da2) > 2:
                    continue
                nb0 = step_ulp(hb0, db0); na1 = step_ulp(ha1, da1); na2 = step_ulp(ha2, da2)
                hc = (nb0, f32(-2.0 * nb0), nb0, na1, na2)
                fpr_c = flat_f32([hc, hc] + lp8_2)
                snrs = []
                for amp in [0.299, 0.300, 0.301, 0.202]:
                    s, oo = sigs[amp]
                    out = array.array("f", [0.0]) * N
                    lib_iu.run_invd_ulp(
                        (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
                        (ctypes.c_float * len(fl_base)).from_buffer(fl_base), 2,
                        (ctypes.c_float * len(fpr_c)).from_buffer(fpr_c), 3,
                        (ctypes.c_float * len(fpo)).from_buffer(fpo), 1,
                        (ctypes.c_float * len(fel)).from_buffer(fel), 4,
                        aa_f, ar_f, 0, 0,
                    )
                    snrs.append(oracle.compare_f32(oo[28800:], out[28800:])["snr_db"])
                avg = sum(snrs) / len(snrs)
                if avg > 107.0 or (db0 == 0 and da1 == 0 and da2 == 0):
                    print(f"  HP(db0={db0:+d}, da1={da1:+d}, da2={da2:+d}): avg={avg:6.2f} | {[round(x, 2) for x in snrs]}")


if __name__ == "__main__":
    main()
