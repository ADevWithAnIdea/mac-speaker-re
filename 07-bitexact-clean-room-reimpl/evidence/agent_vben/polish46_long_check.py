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

    N = 144000  # 3.0s!
    oos = {}
    preds = {}
    for amp in [0.20, 0.30]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        out = array.array("f", [0.0]) * N
        lib_cl.run_clamp(
            (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0, None, 0,
        )
        oos[amp] = np.array(oo, dtype=np.float64)
        preds[amp] = np.array(out, dtype=np.float64)
        print(f"=== amp={amp} (3.0s, 0.5s windows) ===")
        for w in range(6):
            a, b = w * 24000, (w + 1) * 24000
            st = oracle.compare_f32(oo[a:b], out[a:b])
            print(f"  t=[{w*0.5:.1f},{(w+1)*0.5:.1f}s]: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # Compare oracle(0.3)/0.3 vs oracle(0.2)/0.2 at t=[2.5, 3.0s] AND our pred(0.3)/0.3 vs pred(0.2)/0.2!!
    o2 = oos[0.20][120000:] / 0.20; o3 = oos[0.30][120000:] / 0.30
    p2 = preds[0.20][120000:] / 0.20; p3 = preds[0.30][120000:] / 0.30
    print(f"\n=== Scale invariance check at t=[2.5, 3.0s] ===")
    print(f"  oracle(0.3)/0.3 vs oracle(0.2)/0.2: snr={10*np.log10(np.sum(o2**2)/np.sum((o3-o2)**2)):.2f} dB, max_diff={np.max(np.abs(o3-o2)):.3e}")
    print(f"  pred(0.3)/0.3   vs pred(0.2)/0.2  : snr={10*np.log10(np.sum(p2**2)/np.sum((p3-p2)**2)):.2f} dB, max_diff={np.max(np.abs(p3-p2)):.3e}")

    # Also test NLD Type = 1 (x^2? full-wave?) and NLD Type = 2 (atan?) with ALC=1 on 60Hz amp=0.3!
    # Actually check if oracle(0.3)/0.3 vs oracle(0.2)/0.2 ALREADY differs at t=[2.5, 3.0s]!
    # If oracle(0.3)/0.3 != oracle(0.2)/0.2 by 91 dB while pred(0.3)/0.3 == pred(0.2)/0.2 to 140 dB,
    # THAT PROVES THERE IS AN AMPLITUDE-DEPENDENT / FLOATING-POINT-DEPENDENT EFFECT INSIDE ORACLE'S ALC!


if __name__ == "__main__":
    main()
