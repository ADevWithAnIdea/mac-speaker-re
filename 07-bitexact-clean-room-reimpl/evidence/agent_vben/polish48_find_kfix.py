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
        print(f"\n=== amp={amp}: max|err| per 50ms (400 8k-samples = 2400 48k-samples) ===")
        # Also simulate env_in s1/s2/hold to count attacks per 400 samples!
        s1 = f32(0.001); s2 = f32(0.001); hold = 4001
        att_k = []
        for k in range(8000):
            ax = f32(abs(tr_np[k, 0]))
            s1o = s1
            if ax > s1:
                s1 = f32(s1 + f32(aa_f * f32(ax - s1)))
                a2 = aa_f if (s1o > s2) else ar_f
                s2 = f32(s2 + f32(a2 * f32(s1 - s2)))
                hold = 4001
                att_k.append(k)
            else:
                if hold > 0:
                    if ax > f32(0.9 * s1): hold = 4001
                    else: hold -= 1
                else:
                    s1 = f32(s1 + f32(ar_f * f32(ax - s1)))
                s2 = f32(s2 + f32(ar_f * f32(s1 - s2)))
        for w in range(20):
            a8, b8 = w * 400, (w + 1) * 400
            em = np.max(np.abs(e_np[6*a8:6*b8]))
            atts = [k for k in att_k if a8 <= k < b8]
            print(f"  k=[{a8:4d}:{b8:4d}] t=[{w*50:3d},{(w+1)*50:3d}ms]: max|err|={em:.3e} | env_in_att={len(atts)} (last={atts[-1] if atts else None})")

        # Print exact peak values of |y| across all 60Hz half-cycles k=400..8000!
        y_abs = np.abs(tr_np[:, 0])
        peaks = [np.max(y_abs[w*400:(w+1)*400]) for w in range(1, 20)]
        print(f"  max|y| per 50ms: {[f'{p:.7f}' for p in peaks[:6]]} ... {[f'{p:.7f}' for p in peaks[-3:]]}")
        print(f"  max|y| overall k>=400: {np.max(y_abs[400:]):.8f}, s1_final={s1:.8f}, s2_final={s2:.8f}")


if __name__ == "__main__":
    main()
