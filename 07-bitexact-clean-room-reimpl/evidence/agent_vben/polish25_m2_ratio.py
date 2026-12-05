import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    N = 64
    s_imp = array.array("f", [0.0] * (N * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm = array.array("f", [0.0] * N); xm[0] = 1.0

    print("=== 1. Check m2[n]/m2[0] for n=0..5 across fc & p3 (MUST be constant if up[1..5]==0 & H_AI fixed!) ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        for p3 in [4, 8]:
            m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, float(p3))
            ]), 2)[0]
            ratios = [m2[n] / m2[0] for n in range(1, 6)]
            lp = butt_lp_exact(fc, p3 // 2) * 2
            yl = run_t3(lib_bq, lp, xm, 1)
            h0 = m2[0] / (6.0 * yl[0])
            print(f"  fc={fc:6.2f} p3={p3}: h0={h0:.10e} ({f32hex(h0)}) | r[1..5]={[f'{r:.8f}' for r in ratios]}")

    # 2. Check if p5 or p6 affects Monitor=2 AT ALL!
    print("\n=== 2. Check if p5, p6, p4, p7, p8 affect Monitor=2 ===")
    base = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    for pid, val, nm in [(4, 200.0, "f_hi=200"), (5, 4.0, "p5=4"), (6, 4.0, "p6=4"), (7, -60.0, "p7=-60"), (8, -60.0, "p8=-60")]:
        o = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0), ("VirtBass", pid, val)
        ]), 2)[0]
        st = oracle.compare_f32(base, o)
        print(f"  {nm:10s}: diffs={st['diffs']}/{N}, max_abs={st['max_abs']:.3e}")

    # 3. WAIT A SECOND! Check if m2_imp[0..5] changes when we put a 2-sample impulse x=[1, 1, 0, ...] or x=[0, 1, 0, ...]!!
    #    That tells us if there is ANY decimation anti-aliasing filter (e.g. H_AA = H_AI!!) BEFORE decimation by 6!
    print("\n=== 3. Check x=[0, 1, 0, ...] (delayed impulse at n=1, 2, 3, 4, 5) on Monitor=2! ===")
    for delay in range(7):
        sd = array.array("f", [0.0] * (N * 2))
        sd[2 * delay] = 1.0; sd[2 * delay + 1] = 1.0
        o = oracle.deinterleave(oracle.run_box("VirtBass", sd, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        nz = [n for n in range(16) if o[n] != 0.0]
        print(f"  imp at n={delay}: first_nz={nz[:4] if nz else []}, o[0..7]={[f'{o[k]:.3e}' for k in range(8)]}")


if __name__ == "__main__":
    main()
