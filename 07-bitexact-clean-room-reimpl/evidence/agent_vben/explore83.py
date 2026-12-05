import array
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip, zpk2sos, tf2sos

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def f32hex(x): return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # 1. Measure EXACT h_AI[0..40] from Monitor=2 with p3=2, fc=230 on white noise AND impulse!
    #    Wait: with p3=2 (LR2 LP = Butt1*Butt1), check if butt_lp_exact(230, 1)*2 is 0 ULP!
    N = 2048
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N * 2))
    xm_wn = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm_wn[i] = v

    m2_wn_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_wn_512 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp_1 = run_t3(lib_bq, lp4, xm_wn, 1)
    y_lp_512 = run_t3(lib_bq, lp4, xm_wn, 512)
    up_1 = array.array("f", [0.0] * N)
    up_512 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up_1[k] = f32(6.0 * y_lp_1[k])
        up_512[k] = f32(6.0 * y_lp_512[k])

    # Check exact ratio m2_wn_1[0] / up_1[0] = h_AI[0]!!
    h0_meas = m2_wn_1[0] / up_1[0]
    print(f"Exact h_AI[0] measured = {h0_meas:.12e}  ({f32hex(h0_meas)})")

    # Build scipy ellip(7, 1.0, 100.0, 2000/24000) with UNITY-DC PER SECTION!
    sos_sc = ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output="sos")
    sos_udc = []
    for idx, row in enumerate(sos_sc):
        b0, b1, b2, _, a1, a2 = row
        # Normalize section so DC gain = (b0+b1+b2)/(1+a1+a2) == 1.0!
        dc_num = b0 + b1 + b2
        dc_den = 1.0 + a1 + a2
        sc = dc_den / dc_num
        sos_udc.append((f32(b0 * sc), f32(b1 * sc), f32(b2 * sc), f32(a1), f32(a2)))

    print("\nUnity-DC float32 SOS from scipy.signal.ellip(7, 1.0, 100.0, 2000/24000):")
    prod_b0 = 1.0
    for idx, (b0, b1, b2, a1, a2) in enumerate(sos_udc):
        prod_b0 *= b0
        print(f"  s{idx}: b=[{b0:.9f}, {b1:.9f}, {b2:.9f}] a=[1, {a1:.9f}, {a2:.9f}]")
    print(f"  prod(b0) = {prod_b0:.12e}  ({f32hex(prod_b0)})  rel_diff = {(prod_b0 - h0_meas)/h0_meas:+.3e}")

    print("\n=== Test ALL 24 permutations of UNITY-DC ellip(7, 1, 100, 2000/24000) on white noise (bs=1 and bs=512) ===")
    best1 = (-1e9, None)
    best512 = (-1e9, None)
    for perm in permutations(range(4)):
        cand = [sos_udc[i] for i in perm]
        p1 = run_t3(lib_bq, cand, up_1, 1)
        p512 = run_t3(lib_bq, cand, up_512, 512)
        c1 = oracle.compare_f32(m2_wn_1, p1)
        c512 = oracle.compare_f32(m2_wn_512, p512)
        if c1["snr_db"] > best1[0]: best1 = (c1["snr_db"], perm, c1)
        if c512["snr_db"] > best512[0]: best512 = (c512["snr_db"], perm, c512)
    print(f"  bs=1   best perm={best1[1]}: SNR={best1[0]:.2f} dB, max_ulp={best1[2]['max_ulp']}, max_abs={best1[2]['max_abs']:.3e}")
    print(f"  bs=512 best perm={best512[1]}: SNR={best512[0]:.2f} dB, max_ulp={best512[2]['max_ulp']}, max_abs={best512[2]['max_abs']:.3e}")

    # ALSO test: What if the overall gain is multiplied BEFORE or AFTER, with b=[1, b1, 1]?!
    # AND test: What if b0_i are from MATLAB `ellip` or `bilinear` with slightly different fp/Rp/Rs?!
    # Let's check exact frequency response H_AI(e^{jw}) by doing FFT on m2_wn_1 / up_1? No, up_1 is zero-stuffed!
    # We CAN measure exact h_AI[0..255] directly by solving the lower-triangular system on Monitor=2!
    # WAIT: Even simpler! On an impulse x[0]=1 with p3=4, up[0]=6*h_lp[0], up[6]=6*h_lp[6], ...
    # Since up[6k] is KNOWN to 0 ULP, we can solve for h_AI[n] by exact forward substitution!
    # Wait: up[0] = 2.95e-7 while up[96] = 0.06, so forward sub is unstable; INSTEAD, use WHITE NOISE (up[0] ~ 1e-7? No, y_lp[0] ~ 2e-8)!
    # How to get a BIG up[0]?! Just use a HUGE x[0] = 1e6 and CANCEL y_lp[6], y_lp[12], ...?
    # NO!! Even simpler: fit the 11 elliptic SOS parameters DIRECTLY on m2_wn_1 (white noise has FULL bandwidth up to 4 kHz in y_8k, so ALL 3 stopband zeros at 2.1..24 kHz ARE EXCITED BY ALIASING OF 0..4 kHz INTO 4..24 kHz!!)!
    from scipy.optimize import least_squares
    from scipy.signal import sosfilt
    m2_f64 = np.array(m2_wn_1, dtype=np.float64)
    up_f64 = np.array(up_1, dtype=np.float64)

    g0 = 1.0
    p0 = [0.0]
    for idx in range(4):
        b0, b1, b2, _, a1, a2 = sos_sc[idx]
        g0 *= b0
        if idx == 0: p0.append(a1)
        else: p0.extend([b1 / b0, a1, a2])
    p0[0] = g0

    def unpack(p):
        sos = np.zeros((4, 6), dtype=np.float64)
        sos[0] = [p[0], p[0], 0.0, 1.0, p[1], 0.0]
        for i in range(3):
            b1, a1, a2 = p[2 + 3*i : 5 + 3*i]
            sos[i + 1] = [1.0, b1, 1.0, 1.0, a1, a2]
        return sos

    res = least_squares(lambda p: m2_f64 - sosfilt(unpack(p), up_f64), p0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    snr_fit = 10 * np.log10(np.sum(m2_f64**2) / np.sum(res.fun**2))
    print(f"\n=== White-noise 11-param exact fit of H_AI (SNR = {snr_fit:.2f} dB) ===")
    print(f"  g_tot: fit={res.x[0]:.10e}  scipy={p0[0]:.10e}  rel={(res.x[0]-p0[0])/p0[0]:+.3e}  (meas h0={h0_meas:.10e})")
    print(f"  s0 a1: fit={res.x[1]:+.10f}  scipy={p0[1]:+.10f}  diff={res.x[1]-p0[1]:+.3e}")
    for i in range(3):
        b1f, a1f, a2f = res.x[2+3*i:5+3*i]
        b1s, a1s, a2s = p0[2+3*i:5+3*i]
        print(f"  s{i+1} b1: fit={b1f:+.10f}  scipy={b1s:+.10f}  diff={b1f-b1s:+.3e}")
        print(f"  s{i+1} a1: fit={a1f:+.10f}  scipy={a1s:+.10f}  diff={a1f-a1s:+.3e}")
        print(f"  s{i+1} a2: fit={a2f:+.10f}  scipy={a2s:+.10f}  diff={a2f-a2s:+.3e}")

    # Test the fitted SOS (unity-DC normalized, float32) on m2_wn_1 and m2_wn_512!
    sos_fit_udc = []
    # s0: [1, 1, 0, 1, a1, 0] scaled by (1+a1)/2
    a1_0 = res.x[1]; b0_0 = (1.0 + a1_0) / 2.0
    sos_fit_udc.append((f32(b0_0), f32(b0_0), 0.0, f32(a1_0), 0.0))
    for i in range(3):
        b1, a1, a2 = res.x[2+3*i:5+3*i]
        sc = (1.0 + a1 + a2) / (2.0 + b1)
        sos_fit_udc.append((f32(sc), f32(b1 * sc), f32(sc), f32(a1), f32(a2)))
    best_f1 = (-1e9, None)
    best_f512 = (-1e9, None)
    for perm in permutations(range(4)):
        cand = [sos_fit_udc[i] for i in perm]
        c1 = oracle.compare_f32(m2_wn_1, run_t3(lib_bq, cand, up_1, 1))
        c512 = oracle.compare_f32(m2_wn_512, run_t3(lib_bq, cand, up_512, 512))
        if c1["snr_db"] > best_f1[0]: best_f1 = (c1["snr_db"], perm, c1)
        if c512["snr_db"] > best_f512[0]: best_f512 = (c512["snr_db"], perm, c512)
    print(f"\n  Fitted unity-DC f32 bs=1   perm={best_f1[1]}: SNR={best_f1[0]:.2f} dB, max_ulp={best_f1[2]['max_ulp']}")
    print(f"  Fitted unity-DC f32 bs=512 perm={best_f512[1]}: SNR={best_f512[0]:.2f} dB, max_ulp={best_f512[2]['max_ulp']}")


if __name__ == "__main__":
    main()
