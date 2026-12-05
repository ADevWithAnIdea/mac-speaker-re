import array
import cmath
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip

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


def main():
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

    # 1. Test Rs = 99.999987 (and sweep Rs in [99.999980, 100.000000]) across ALL 24 perms!
    print("=== 1. Test Rs sweep around 99.999987 on clean impulse (bs=1 & bs=512) ===")
    for rs in (100.0, 99.999990, 99.999987, 99.999985, 99.999983):
        sos = ellip(7, 1.0, rs, 1.0 / 12.0, output="sos")
        sl = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos]
        b1 = (-1e9, None); b5 = (-1e9, None)
        for perm in permutations(range(4)):
            cand = [sl[i] for i in perm]
            c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, cand, up1, 1))
            c5 = oracle.compare_f32(m2_512, run_t3(lib_bq, cand, up5, 512))
            if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], perm, c1["diffs"], c1["max_ulp"])
            if c5["snr_db"] > b5[0]: b5 = (c5["snr_db"], perm, c5["diffs"], c5["max_ulp"])
        print(f"  Rs={rs:.6f} (g={f32hex(sos[0,0])}): bs=1 {b1[0]:6.2f}dB (diffs={b1[2]}, ulp={b1[3]}, p={b1[1]}) | bs=512 {b5[0]:6.2f}dB (p={b5[1]})")

    # 2. Test truncated theta series for k (AND sn/cn/dn!) in classic elliptic design!
    print("\n=== 2. Check truncated theta series for k (q^2 vs q^4) ===")
    # Compute exact q1 and q = q1^(1/7):
    from scipy.special import ellipk
    ep = math.sqrt(10.0 ** 0.1 - 1.0)
    es = math.sqrt(10.0 ** 10.0 - 1.0)
    k1 = ep / es
    K1 = ellipk(k1 * k1)
    K1p = ellipk(1.0 - k1 * k1)
    q1 = math.exp(-math.pi * K1p / K1)
    q = q1 ** (1.0 / 7.0)
    k_exact = 4.0 * math.sqrt(q) * ((1.0 + q**2 + q**6) / (1.0 + 2*q + 2*q**4))**2
    k_no_q4 = 4.0 * math.sqrt(q) * ((1.0 + q**2) / (1.0 + 2*q))**2
    k_1term = 4.0 * math.sqrt(q) * (1.0 / (1.0 + 2*q))**2
    print(f"  q = {q:.12f}")
    print(f"  k_exact = {k_exact:.12f}")
    print(f"  k_no_q4 = {k_no_q4:.12f}  (rel = {(k_no_q4 - k_exact)/k_exact:+.3e})")
    print(f"  k_1term = {k_1term:.12f}  (rel = {(k_1term - k_exact)/k_exact:+.3e})")

    # Build SOS using k_no_q4!
    from stages.stage02_virtbass import _elliptic_k, _ellip_sn_cn_dn
    for tag, k_use in [("k_exact", k_exact), ("k_no_q4", k_no_q4)]:
        m = k_use * k_use
        K = _elliptic_k(m)
        vlo, vhi = 0.0, K1p * (1.0 - 1e-12)
        for _ in range(100):
            vm = 0.5 * (vlo + vhi)
            sn_v, cn_v, _ = _ellip_sn_cn_dn(vm, 1.0 - k1 * k1)
            if (sn_v / cn_v).real < 1.0 / ep: vlo = vm
            else: vhi = vm
        v0 = 0.5 * (vlo + vhi) * (K / (7.0 * K1))
        wa = math.tan(math.pi / 24.0)
        sn_v, cn_v, _ = _ellip_sn_cn_dn(v0, 1.0 - m)
        p0 = -(sn_v / cn_v).real * wa
        a0_0 = 1.0 - p0; b0_0 = -p0 / a0_0; a1_0 = (-1.0 - p0) / a0_0
        g_tot = b0_0
        quads = []
        for i in range(1, 4):
            u_i = (2 * i - 1) * K / 7.0
            _, cn_u, dn_u = _ellip_sn_cn_dn(u_i, m)
            z_im = wa / (k_use * (cn_u / dn_u).real)
            _, cn_p, dn_p = _ellip_sn_cn_dn(complex(u_i, -v0), m)
            p_ = 1j * (cn_p / dn_p) * wa
            if p_.real > 0: p_ = complex(-p_.real, p_.imag)
            p2 = p_.real**2 + p_.imag**2; z2 = z_im**2
            g_dc = p2 / z2
            a0 = 1.0 - 2.0 * p_.real + p2
            a1 = (2.0 * p2 - 2.0) / a0
            a2 = (1.0 + 2.0 * p_.real + p2) / a0
            b0 = g_dc * (1.0 + z2) / a0
            b1 = g_dc * (2.0 * z2 - 2.0) / a0
            g_tot *= b0
            quads.append((a2, b1 / b0, a1, a2))
        quads.sort(key=lambda t: t[0])
        sl = [(f32(g_tot), f32(g_tot), 0.0, f32(a1_0), 0.0)] + [(1.0, f32(q_[1]), 1.0, f32(q_[2]), f32(q_[3])) for q_ in quads]
        b1 = (-1e9, None)
        for perm in permutations(range(4)):
            c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, [sl[i] for i in perm], up1, 1))
            if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], perm, c1["diffs"], c1["max_ulp"])
        print(f"  {tag:10s}: g_tot={g_tot:.10e} ({f32hex(g_tot)})  bs=1 {b1[0]:6.2f}dB (diffs={b1[2]}, ulp={b1[3]}, p={b1[1]})")

    # 3. ALSO CHECK: On clean impulse m2_1, what happens when we check ALL 11 coefficients of `ellip(7, 1, 99.999987, 1/12)`
    #    with UNITY-DC scaling and ALL 6 pole-zero pairings?!
    sos99 = ellip(7, 1.0, 99.999987, 1.0 / 12.0, output="sos")
    # Print first 6 samples of m2_1 vs sos99!
    sl99 = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos99]
    p99 = run_t3(lib_bq, [sl99[3], sl99[1], sl99[2], sl99[0]], up1, 1)
    print("\n=== 3. First 12 samples of m2_1 vs ellip(7, 1, 99.999987, 1/12) ===")
    for n in range(12):
        ix = struct.unpack("<i", struct.pack("<f", p99[n]))[0]
        iy = struct.unpack("<i", struct.pack("<f", m2_1[n]))[0]
        print(f"  n={n:2d}: oracle={m2_1[n]:+.8e} ({f32hex(m2_1[n])})  pred={p99[n]:+.8e} ({f32hex(p99[n])})  ulp={ix-iy:+5d}")


if __name__ == "__main__":
    main()
