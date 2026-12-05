import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3, run_bqm
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def main():
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    # Extract the 4 pole sections:
    # s0 (1st-order): a1_0 -> AP1: (a1_0, 1.0, 0.0, a1_0, 0.0)   [NO z^-1! Pure 1st-order AP: (a1 + z^-1)/(1 + a1 z^-1)!]
    # s1 (2nd-order): a1_1, a2_1 -> AP2: (a2_1, a1_1, 1.0, a1_1, a2_1)
    # s2 (2nd-order): a1_2, a2_2 -> AP2: (a2_2, a1_2, 1.0, a1_2, a2_2)
    # s3 (2nd-order): a1_3, a2_3 -> AP2: (a2_3, a1_3, 1.0, a1_3, a2_3)
    a1_0 = f32(sos_sc[0, 4])
    a1_1, a2_1 = f32(sos_sc[1, 4]), f32(sos_sc[1, 5])
    a1_2, a2_2 = f32(sos_sc[2, 4]), f32(sos_sc[2, 5])
    a1_3, a2_3 = f32(sos_sc[3, 4]), f32(sos_sc[3, 5])

    ap0 = (a1_0, 1.0, 0.0, a1_0, 0.0)
    ap1 = (a2_1, a1_1, 1.0, a1_1, a2_1)
    ap2 = (a2_2, a1_2, 1.0, a1_2, a2_2)
    ap3 = (a2_3, a1_3, 1.0, a1_3, a2_3)

    # Check exact impulse response at n=0 of 0.5*(A0 + A1) in f64 AND f32!
    # Branch 0 = {ap0, ap2}, Branch 1 = {ap1, ap3} (alternating pole angles!)
    h0_f64 = 0.5 * (sos_sc[0, 4] * sos_sc[2, 5] + sos_sc[1, 5] * sos_sc[3, 5])
    h0_f32 = f32(0.5 * f32(f32(a1_0 * a2_2) + f32(a2_1 * a2_3)))
    print(f"Parallel AP h[0] f64 = {h0_f64:.10e} ({f32hex(h0_f64)})")
    print(f"Parallel AP h[0] f32 = {h0_f32:.10e} ({f32hex(h0_f32)})")
    print(f"Measured    h[0]     = 2.0610585125e-05 (0x37ace4e5)")

    # Test BOTH white noise AND clean impulse on bs=1, bs=4, bs=8, bs=512!!
    rng = np.random.default_rng(777)
    N = 1024
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    lp4 = butt_lp_exact(230.0, 2) * 2

    print("\n=== TEST PARALLEL ALLPASS H_AI = 0.5*(A0 + A1) ON MONITOR=2 WHITE NOISE ===")
    for bs in (1, 4, 8, 512):
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        yl = run_t3(lib_bq, lp4, xm, bs)
        up = array.array("f", [0.0] * N)
        for k in range(0, N, 6):
            up[k] = f32(6.0 * yl[k])
        # Also test 3.0 * yl[k] (so 0.5 is folded into 3.0!)
        up3 = array.array("f", [0.0] * N)
        for k in range(0, N, 6):
            up3[k] = f32(3.0 * yl[k])

        for b0_ord, b1_ord, tag in [
            ([ap0, ap2], [ap1, ap3], "A0=[0,2] A1=[1,3]"),
            ([ap2, ap0], [ap1, ap3], "A0=[2,0] A1=[1,3]"),
            ([ap0, ap2], [ap3, ap1], "A0=[0,2] A1=[3,1]"),
            ([ap2, ap0], [ap3, ap1], "A0=[2,0] A1=[3,1]"),
        ]:
            y0 = run_t3(lib_bq, b0_ord, up, bs)
            y1 = run_t3(lib_bq, b1_ord, up, bs)
            pred = array.array("f", [f32(0.5 * f32(y0[i] + y1[i])) for i in range(N)])
            c = oracle.compare_f32(m2, pred)
            # Also try 3.0 pre-mult
            y0_3 = run_t3(lib_bq, b0_ord, up3, bs)
            y1_3 = run_t3(lib_bq, b1_ord, up3, bs)
            pred3 = array.array("f", [f32(y0_3[i] + y1_3[i]) for i in range(N)])
            c3 = oracle.compare_f32(m2, pred3)
            print(f"  bs={bs:3d} {tag}: 0.5*(y0+y1) SNR={c['snr_db']:7.2f}dB (diffs={c['diffs']:4d}, ulp={c['max_ulp']:4d}) | 3*(y0+y1) SNR={c3['snr_db']:7.2f}dB (diffs={c3['diffs']:4d}, ulp={c3['max_ulp']:4d})")


if __name__ == "__main__":
    main()
