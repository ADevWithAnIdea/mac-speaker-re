import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, sosfilt
from scipy.special import ellipk

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


def main():
    # 1. Check exact Rs = 100.0 - 1.2826e-5 on BOTH impulse h[0..5] AND white noise (N=4096, bs=1, 4, 512)!
    N = 4096
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

    s_imp = array.array("f", [0.0] * (128 * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    xm_i = array.array("f", [0.0] * 128); xm_i[0] = 1.0
    yl_i = run_t3(lib_bq, lp4, xm_i, 1)
    up_i = array.array("f", [0.0] * 128)
    for k in range(0, 128, 6): up_i[k] = f32(6.0 * yl_i[k])

    for label, rs in [("Rs=100.0", 100.0), ("Rs=100-1.28e-5", 100.0 - 1.2826e-5), ("Rs=100-1.30e-5", 100.0 - 1.30e-5)]:
        sos = ellip(7, 1.0, rs, 1.0 / 12.0, output="sos")
        sc = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos]
        cand = [sc[i] for i in (3, 2, 1, 0)]
        qi = run_t3(lib_bq, cand, up_i, 1)
        q1 = run_t3(lib_bq, cand, up1, 1)
        q5 = run_t3(lib_bq, cand, up5, 512)
        print(f"  {label:16s}: imp[0..5] ulps={[ulp_diff(qi[k], m2_imp[k]) for k in range(6)]} | imp_snr={oracle.compare_f32(m2_imp, qi)['snr_db']:.2f} | wn_bs1={oracle.compare_f32(m2_1, q1)['snr_db']:.2f} wn_bs512={oracle.compare_f32(m2_5, q5)['snr_db']:.2f} dB")

    # 2. Check what standard elliptic formula produces dRs ≈ -1.28e-5 dB (Wait: check k_1, q_1, q, k!)
    ep = math.sqrt(10.0 ** 0.1 - 1.0)
    es = math.sqrt(10.0 ** 10.0 - 1.0)
    k1 = ep / es
    q1 = math.exp(-math.pi * ellipk(1.0 - k1**2) / ellipk(k1**2))
    q = q1 ** (1.0 / 7.0)
    def k_from_q(qv):
        num = 1.0 + sum(qv**(m*(m+1)) for m in range(1, 8))
        den = 1.0 + sum(2.0 * qv**(m*m) for m in range(1, 8))
        return 4.0 * math.sqrt(qv) * (num / den) ** 2
    k_ex = k_from_q(q)

    # What k corresponds to Rs = 100.0 - 1.2826e-5?
    es2 = math.sqrt(10.0 ** ((100.0 - 1.2826e-5) / 10.0) - 1.0)
    k1_2 = ep / es2
    q1_2 = math.exp(-math.pi * ellipk(1.0 - k1_2**2) / ellipk(k1_2**2))
    q_2 = q1_2 ** (1.0 / 7.0)
    k_2 = k_from_q(q_2)
    print(f"\n  k_ex = {k_ex:.12f}, k(Rs-1.28e-5) = {k_2:.12f}, rel_dk = {(k_2 - k_ex)/k_ex*1e6:+.4f} ppm")
    print(f"  q_ex = {q:.12f}, q(Rs-1.28e-5) = {q_2:.12f}, rel_dq = {(q_2 - q)/q*1e6:+.4f} ppm")

    # WAIT A SECOND!! CHECK k_from_q(q) WITH ONLY 1 TERM vs 2 TERMS, OR K(k1) = pi/2!
    # Wait: in our own stage02_virtbass.py, earlier we saw 1-k1^2 lost precision!
    # What if Apple's C++ elliptic design computes k1p = sqrt(1 - k1^2) in DOUBLE, OR computes q1 using
    # u = (1 - sqrt(k1p)) / (2*(1 + sqrt(k1p)))  <--- CLASSIC TEXTBOOK FORMULA (Antoniou / Parks-Burrus / Oppenheim)!!
    # CHECK CATASTROPHIC CANCELLATION IN (1 - sqrt(k1p)) IN DOUBLE!!
    k1p = math.sqrt(1.0 - k1 * k1)
    sk1p = math.sqrt(k1p)
    u_naive = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    q1_naive = u_naive + 2.0 * u_naive**5 + 15.0 * u_naive**9 + 150.0 * u_naive**13
    q_naive = q1_naive ** (1.0 / 7.0)
    k_naive = k_from_q(q_naive)
    print(f"  CLASSIC TEXTBOOK u=(1-sqrt(k1p))/(2*(1+sqrt(k1p))) in f64:")
    print(f"    u_naive  = {u_naive:.16e}")
    print(f"    q1_naive = {q1_naive:.16e} vs q1_ex = {q1:.16e} (rel={(q1_naive-q1)/q1*1e6:+.4f} ppm)")
    print(f"    k_naive  = {k_naive:.12f} (rel_dk = {(k_naive - k_ex)/k_ex*1e6:+.4f} ppm)!!!")

    # ALSO check if 1 - sqrt(sqrt(1 - k1^2)) with k1p = sqrt(1 - k1^2) vs pow(1 - k1*k1, 0.25)!
    u_pow = (1.0 - (1.0 - k1 * k1) ** 0.25) / (2.0 * (1.0 + (1.0 - k1 * k1) ** 0.25))
    q_pow = u_pow ** (1.0 / 7.0)
    k_pow = k_from_q(q_pow)
    print(f"  CLASSIC TEXTBOOK u=(1-(1-k1^2)^0.25)/(2*(1+(1-k1^2)^0.25)) in f64:")
    print(f"    q1_pow   = {u_pow:.16e} (rel={(u_pow-q1)/q1*1e6:+.4f} ppm)")
    print(f"    k_pow    = {k_pow:.12f} (rel_dk = {(k_pow - k_ex)/k_ex*1e6:+.4f} ppm)!!!")


if __name__ == "__main__":
    main()
