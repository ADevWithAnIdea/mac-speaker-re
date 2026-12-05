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
    for amp in [0.20, 0.30]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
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
        print(f"\n=== amp={amp}: max|u| and count(|u|>1.0) vs max|err| per 50ms ===")
        for w in range(12):
            a8, b8 = w * 400, (w + 1) * 400
            em = np.max(np.abs(e_np[6*a8:6*b8]))
            u_w = np.abs(tr_np[a8:b8, 2])
            gt1 = np.where(u_w > 1.0)[0]
            print(f"  k=[{a8:4d}:{b8:4d}] max|err|={em:.3e} | max|u|={np.max(u_w):.8f} count(|u|>1)={len(gt1):2d} (first={a8+int(gt1[0]) if len(gt1) else None})")

        # ALSO test: what if we feed the EXACT SAME signal with a 0.5% higher amp=0.3005, 0.301, 0.299?
        # Wait: FIRST check if u > 1.0 is the trigger! Look at amp=0.2 vs amp=0.3!
        # WAIT A SECOND! Check if NLD=3 with ALC=1 does something special ONLY when u > 1.0 or when ei is computed!
        # Let's check NLD=0, 1, 2, 3, 4 on amp=0.20 vs amp=0.30!
    print("\n=== Test if amp=0.30 has 10Hz/120Hz error on OTHER NLD types (p9=0,1,2,3,4) — check oracle(0.3) vs oracle(0.2) ===")
    # Actually let's check what happens on amp=0.30 when we add +1 ULP to ei_buf[k] (so |u| <= 1.0 ALWAYS!!)!


if __name__ == "__main__":
    main()
