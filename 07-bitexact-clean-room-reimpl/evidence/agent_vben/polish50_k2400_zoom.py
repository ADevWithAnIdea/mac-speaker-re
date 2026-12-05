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
from polish38_u_clamp import lib_cl, flat_f32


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
    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.2 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s[2 * i] = v; s[2 * i + 1] = v
    oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]
    out = array.array("f", [0.0]) * N
    tr = array.array("f", [0.0]) * (8000 * 5)
    lib_cl.run_clamp(
        (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
        (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
        (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
        (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
        (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
        1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0,
        (ctypes.c_float * len(tr)).from_buffer(tr), 8000,
    )
    o_np = np.array(oo, dtype=np.float64); p_np = np.array(out, dtype=np.float64)
    e_np = o_np - p_np
    tr_np = np.array(tr, dtype=np.float64).reshape(-1, 5)

    # Check BOTH exact 800-sample windows and 50-sample windows around k=2000..2900!
    print("=== 1. amp=0.20 zoom k=2100..2800 (50-sample windows) ===")
    for k0 in range(2100, 2800, 50):
        em = np.max(np.abs(e_np[6*k0:6*(k0+50)]))
        print(f"  k=[{k0:4d}:{k0+50:4d}]: max|err|={em:.3e} | ei={tr_np[k0,1]:.8f} eo={tr_np[k0,4]:.8f}")

    # WAIT A SECOND! Check if oracle's s_in or s_out is sensitive to a tiny 1-sample DC / impulse at amp=0.2 vs 0.3!
    # Also check: WHAT IF we run amp=0.20 and amp=0.30 with bs=1 (SCALAR biquads!) vs bs=48?!
    print("\n=== 2. Check amp=0.05..0.90 at bs=1 (SCALAR!) vs bs=48 ===")
    for amp in [0.05, 0.10, 0.20, 0.30, 0.50, 0.60]:
        s2 = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s2[2 * i] = v; s2[2 * i + 1] = v
        oo1 = oracle.deinterleave(oracle.run_box("VirtBass", s2, block_size=1, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        out1 = array.array("f", [0.0]) * N
        lib_cl.run_clamp(
            (ctypes.c_float * len(s2)).from_buffer(s2), (ctypes.c_float * N).from_buffer(out1), N, 1,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0, None, 0,
        )
        print(f"  bs=1 amp={amp:.2f}: [0:.5s]={oracle.compare_f32(oo1[:24000], out1[:24000])['snr_db']:6.2f} | [.6:1s]={oracle.compare_f32(oo1[28800:], out1[28800:])['snr_db']:6.2f} dB")


if __name__ == "__main__":
    main()
