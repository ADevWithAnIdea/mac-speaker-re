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
    def run_amp(amp, tr_len=100):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        out = array.array("f", [0.0]) * N
        tr = array.array("f", [0.0]) * (tr_len * 5)
        lib_cl.run_clamp(
            (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0,
            (ctypes.c_float * len(tr)).from_buffer(tr), tr_len,
        )
        return oo, out, np.array(tr, dtype=np.float64).reshape(-1, 5)

    print("=== 1. Fine amp scan between 0.052 and 0.062! ===")
    for amp in [0.052, 0.053, 0.054, 0.055, 0.056, 0.057, 0.058, 0.059, 0.060, 0.062]:
        oo, pred, tr = run_amp(amp, tr_len=200)
        st = oracle.compare_f32(oo, pred)
        print(f"  amp={amp:.3f}: max(ei)={np.max(tr[:,1]):.6f} max(eo)={np.max(tr[:,4]):.6f} max|u|={np.max(np.abs(tr[:,2])):.6f} | snr={st['snr_db']:6.2f} dB max_abs={st['max_abs']:.2e}")

    print("\n=== 2. Inspect k=25..55 (8 kHz) at amp=0.30 and amp=0.056 vs amp=0.055! ===")
    for amp in [0.055, 0.057, 0.20, 0.30]:
        oo, pred, tr = run_amp(amp, tr_len=80)
        o_np = np.array(oo[:480], dtype=np.float64); p_np = np.array(pred[:480], dtype=np.float64)
        e_np = o_np - p_np
        print(f"\n  --- amp={amp} ---")
        for k in range(25, 55):
            e_blk = np.max(np.abs(e_np[6*k:6*(k+1)]))
            if e_blk > 1e-8 or k in (35, 36, 37, 38, 39, 40, 41, 42):
                print(f"    k={k:2d} (n={6*k:3d}): y={tr[k,0]:+.6f} ei={tr[k,1]:.6f} u={tr[k,2]:+.6f} sp={tr[k,3]:+.6f} eo={tr[k,4]:.6f} | max|err[6k..]|={e_blk:.3e}")


if __name__ == "__main__":
    main()
