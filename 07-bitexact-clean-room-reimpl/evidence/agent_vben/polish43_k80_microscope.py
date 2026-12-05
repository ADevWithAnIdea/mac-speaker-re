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

    N = 12000
    for amp in [0.053, 0.054, 0.055, 0.056, 0.057]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        out = array.array("f", [0.0]) * N
        tr = array.array("f", [0.0]) * (2000 * 5)
        lib_cl.run_clamp(
            (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0,
            (ctypes.c_float * len(tr)).from_buffer(tr), 2000,
        )
        o_np = np.array(oo, dtype=np.float64); p_np = np.array(out, dtype=np.float64)
        e_np = o_np - p_np
        tr_np = np.array(tr, dtype=np.float64).reshape(-1, 5)
        # Re-simulate s1, s2, hold in Python to see EVERY attack event!
        s1 = f32(0.001); s2 = f32(0.001); hold = 4001
        ev = []
        for k in range(250):
            ax = f32(abs(tr_np[k, 0]))
            s1_old = s1
            att = (ax > s1)
            if att:
                s1 = f32(s1 + f32(aa_f * f32(ax - s1)))
                f2 = (s1_old > s2)
                a2 = aa_f if f2 else ar_f
                s2 = f32(s2 + f32(a2 * f32(s1 - s2)))
                hold = 4001
                if k >= 60:
                    ev.append((k, ax, s1_old, s2, int(f2), tr_np[k, 2]))
            else:
                if hold > 0:
                    if ax > f32(0.9 * s1): hold = 4001
                    else: hold -= 1
                else:
                    s1 = f32(s1 + f32(ar_f * f32(ax - s1)))
                s2 = f32(s2 + f32(ar_f * f32(s1 - s2)))
        big = [k for k in range(250) if np.max(np.abs(e_np[6*k:6*(k+1)])) > 2e-7]
        print(f"\n=== amp={amp:.3f}: snr={oracle.compare_f32(oo, out)['snr_db']:.2f} dB, first big k={big[:6]} ===")
        for item in ev:
            k, ax, s1o, s2v, f2, uv = item
            print(f"  ATT k={k:3d}: ax={ax:.7f} s1_old={s1o:.7f} (ax-s1o={ax-s1o:+.2e}) s2={s2v:.7f} fast2={f2} u={uv:+.6f} | err@k+15={np.max(np.abs(e_np[6*(k+15):6*(k+16)])):.2e}")


if __name__ == "__main__":
    main()
