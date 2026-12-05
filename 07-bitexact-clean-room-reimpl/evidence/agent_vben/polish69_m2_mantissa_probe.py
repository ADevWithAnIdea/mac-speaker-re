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
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    # Probe m2[0] for 20 different input impulse amplitudes x[0] at fc=230, p3=4, bs=1!
    # Check if m2[0] == f32(up[0] * g) with 0 ULP across ALL 20 amplitudes for ANY single float32 g!
    lp4 = butt_lp_exact(230.0, 2) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(42)
    amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 20)]

    obs = []
    for a in amps:
        s = array.array("f", [0.0] * 16); s[0] = a; s[1] = a
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        # Exact up[0] = 6 * b0_lp * (b0_lp * a)
        yl0 = f32(f32(a * b0_lp) * b0_lp)
        up0 = f32(6.0 * yl0)
        obs.append((a, yl0, up0, m2[0]))

    # Test single-multiply g around 0x37ace4e6 (both pre-6: f32(up0 * g) AND fold-6: f32(yl0 * g6)!)
    print("=== 1. Test if m2[0] = f32(up0 * g) is 0 ULP across all 20 mantissas! ===")
    base_g = 0x37ace4e6
    for dg in range(-4, 5):
        g = struct.unpack("<f", struct.pack("<I", base_g + dg))[0]
        ulps = [ulp_diff(f32(up0 * g), m0) for (_, _, up0, m0) in obs]
        print(f"  pre6  g=0x{base_g+dg:08x}: max|ulp|={max(abs(u) for u in ulps)}, zero_cnt={ulps.count(0):2d}/20, ulps={ulps}")

    print("\n=== 2. Test if m2[0] = f32(yl0 * g6) (6.0 folded into g!) is 0 ULP across all 20 mantissas! ===")
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g6_val = f32(6.0 * math.prod(s[0] for s in sd))
    base_g6 = struct.unpack("<I", struct.pack("<f", g6_val))[0]
    for dg in range(-4, 5):
        g6 = struct.unpack("<f", struct.pack("<I", base_g6 + dg))[0]
        ulps = [ulp_diff(f32(yl0 * g6), m0) for (_, yl0, _, m0) in obs]
        print(f"  fold6 g=0x{base_g6+dg:08x}: max|ulp|={max(abs(u) for u in ulps)}, zero_cnt={ulps.count(0):2d}/20, ulps={ulps}")

    print("\n=== 3. Test 4-section multiply (unity_DC, eq_g, pre6 vs post6) across all 20 mantissas! ===")
    g_tot = math.prod(s[0] for s in sd)
    u_b0s = [f32(s[0]) for s in sd]
    eq_b0 = f32(g_tot ** 0.25)
    for nm, seq in [
        ("unity_DC (3,2,1,0) pre6", [u_b0s[3], u_b0s[2], u_b0s[1], u_b0s[0]]),
        ("unity_DC (2,3,1,0) pre6", [u_b0s[2], u_b0s[3], u_b0s[1], u_b0s[0]]),
        ("eq_g pre6",               [eq_b0, eq_b0, eq_b0, eq_b0]),
        ("on_s0 + post6",           [f32(g_tot), f32(6.0)]),
    ]:
        ulps = []
        for (a, yl0, up0, m0) in obs:
            v = yl0 if "post6" in nm else up0
            for c in seq:
                v = f32(v * c)
            ulps.append(ulp_diff(v, m0))
        print(f"  {nm:26s}: max|ulp|={max(abs(u) for u in ulps)}, zero_cnt={ulps.count(0):2d}/20, ulps={ulps}")

    # 4. Also check m2[0] ratio m0 / yl0 in double across all 20 mantissas!
    ratios = [m0 / (6.0 * yl0) for (_, yl0, _, m0) in obs]
    print(f"\n  Mean m0/(6*yl0) = {np.mean(ratios):.12e} ({f32hex(np.mean(ratios))}), std = {np.std(ratios):.3e} (1 ULP = 1.82e-12)")


if __name__ == "__main__":
    main()
