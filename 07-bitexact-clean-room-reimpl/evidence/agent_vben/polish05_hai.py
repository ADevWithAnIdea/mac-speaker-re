import array
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # 1. Measure h_AI[0] = m2_imp[0] / (6 * y_lp[0]) across multiple (fc, p3) to confirm LR_LP b0 is 0 ULP!
    print("=== 1. Verify h_AI[0] across multiple (fc, p3) on simple x[0]=1.0 impulse (bs=1) ===")
    im = array.array("f", [0.0] * 128); im[0] = 1.0; im[1] = 1.0
    xm = array.array("f", [1.0] + [0.0] * 63)
    for fc in (60.0, 100.0, 119.65323638916016, 150.0, 230.0):
        for p3, oh in ((4.0, 2), (6.0, 3), (8.0, 4)):
            m2 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, p3)
            ]), 2)[0]
            lp = butt_lp_exact(fc, oh) * 2
            yl = run_t3(lib_bq, lp, xm, 1)
            pol = -1.0 if (oh % 2 == 1) else 1.0
            u0 = f32(6.0 * pol * yl[0])
            h0 = m2[0] / u0
            print(f"  fc={fc:6.2f} p3={int(p3)}: m2[0]={m2[0]:+.8e}  u0={u0:+.8e}  h_AI[0]={h0:.10e} ({f32hex(h0)})")

    # 2. Check float32 elliptic design (entire AGM + bilinear in float32!) vs float64!
    print("\n=== 2. Check float32 bilinear / float32 elliptic design ===")
    z, p, k_g = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="zpk")
    # Also check elliptic prototype in s-plane -> float32 bilinear!
    from scipy.signal import ellipap
    z_a, p_a, k_a = ellipap(7, 1.0, 100.0)
    for name, wa in [
        ("f64 tan(pi/24)", math.tan(math.pi / 24.0)),
        ("f32 tanf(pi/24)", libm.tanf(ctypes.c_float(f32(math.pi) / f32(24.0)))),
        ("f32 tanf(2*pi*2000/96000)", libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(2000.0) / f32(48000.0))))),
        ("f32 sin/cos prewarp", f32(libm.sinf(ctypes.c_float(f32(math.pi/24.0))) / libm.cosf(ctypes.c_float(f32(math.pi/24.0))))),
    ]:
        # Bilinear: s -> (1/wa)*(z-1)/(z+1), so z = (1 + wa*s)/(1 - wa*s)
        # Gain at z -> inf: k_a * prod(wa) / ... -> actually DC gain = 1.0:
        zp = [(1.0 + wa * s) / (1.0 - wa * s) for s in p_a]
        zz = [(1.0 + wa * s) / (1.0 - wa * s) for s in z_a] + [-1.0]
        # Overall gain so H(1) = 1:
        num1 = np.prod([1.0 - v for v in zz]).real
        den1 = np.prod([1.0 - v for v in zp]).real
        kg = den1 / num1
        print(f"  {name:26s}: wa={wa:.10f}  k_g={kg:.10e} ({f32hex(kg)})")

    # 3. Check if 6-digit / 7-digit decimal rounding of scipy ellip SOS explains 0x37ace4e5!
    #    Wait: ALSO check exact `b0_i` if each section is computed in float32 as `(1+a1+a2)/(2+b1)` from f32(a1,a2,b1)!
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    prod_udc_f32 = 1.0
    print("\n=== 3. Check unity-DC b0 computed in float32 from float32 (b1, a1, a2) ===")
    for i, r in enumerate(sos_sc):
        b1f, a1f, a2f = f32(r[1] / r[0]), f32(r[4]), f32(r[5])
        if i == 0:
            b0f = f32(f32(1.0 + a1f) / 2.0)
        else:
            b0f = f32(f32(f32(1.0 + a1f) + a2f) / f32(2.0 + b1f))
        prod_udc_f32 = f32(prod_udc_f32 * b0f)
        print(f"  s{i}: b0f={b0f:.9f} ({f32hex(b0f)})  b1={f32(b0f*b1f):.9f}  a1={a1f:.9f}  a2={a2f:.9f}")
    print(f"  prod_udc_f32 = {prod_udc_f32:.10e} ({f32hex(prod_udc_f32)})  vs meas 2.0610585e-5 (0x37ace4e5)")

    # 4. Run exhaustive 6 pairings x 24 perms x gain schemes on CLEAN IMPULSE x[0]=1.0 (N=1024, p3=4, fc=230, bs=1 AND bs=512)!
    print("\n=== 4. Exhaustive search on CLEAN IMPULSE x[0]=1.0 (p3=4, fc=230, bs=1 & bs=512) ===")
    N = 1024
    im_c = array.array("f", [0.0] * (N * 2)); im_c[0] = 1.0; im_c[1] = 1.0
    xm_c = array.array("f", [1.0] + [0.0] * (N - 1))
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_512 = oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm_c, 1)
    yl5 = run_t3(lib_bq, lp4, xm_c, 512)
    up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

    rp = [v.real for v in p if abs(v.imag) < 1e-9][0]
    cp = sorted([v for v in p if v.imag > 1e-9], key=lambda v: abs(v))
    cz = sorted([v for v in z if v.imag > 1e-9], key=lambda v: -2.0 * v.real, reverse=True)

    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    for scheme in ("all_on_s0", "all_on_first", "unity_DC", "equal_g1/4"):
        b1 = (-1e9, None); b5 = (-1e9, None)
        for zperm in permutations(range(3)):
            base = [(1.0, 1.0, 0.0, -rp, 0.0)]
            for i in range(3):
                pi = cp[i]; zi = cz[zperm[i]]
                base.append((1.0, -2.0 * zi.real, 1.0, -2.0 * pi.real, abs(pi) ** 2))
            for sperm in permutations(range(4)):
                ordered = [base[i] for i in sperm]
                if scheme == "all_on_s0":
                    secs = [scale_s(s, k_g if sperm[idx] == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme == "all_on_first":
                    secs = [scale_s(s, k_g if idx == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme == "unity_DC":
                    secs = [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in ordered]
                elif scheme == "equal_g1/4":
                    secs = [scale_s(s, k_g ** 0.25) for s in ordered]
                c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, secs, up1, 1))
                c5 = oracle.compare_f32(m2_512, run_t3(lib_bq, secs, up5, 512))
                if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], zperm, sperm, c1["max_ulp"])
                if c5["snr_db"] > b5[0]: b5 = (c5["snr_db"], zperm, sperm, c5["max_ulp"])
        print(f"  {scheme:12s}: bs=1 {b1[0]:6.2f}dB (zp={b1[1]}, sp={b1[2]}) | bs=512 {b5[0]:6.2f}dB (zp={b5[1]}, sp={b5[2]})")


if __name__ == "__main__":
    main()
