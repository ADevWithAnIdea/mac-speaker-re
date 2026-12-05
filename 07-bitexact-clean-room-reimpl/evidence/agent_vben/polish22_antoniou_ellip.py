import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, lp2lp_zpk, bilinear_zpk, zpk2sos, sosfilt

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


def design_antoniou_ellip(N_ord, Rp, Rs, fc, fs, use_naive_u=True, use_k_from_q=True, q_terms=6, norm_type="dc_per_sec"):
    """
    Classic Antoniou (1993) / Parks-Burrus / Lutovac theta-series elliptic filter design
    (also matches MATLAB/textbook direct formulas).
    """
    ep = math.sqrt(10.0 ** (Rp / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (Rs / 10.0) - 1.0)
    k1 = ep / es
    if use_naive_u:
        k1p = math.sqrt(1.0 - k1 * k1)
        sk1p = math.sqrt(k1p)
        u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    else:
        # Exact (1 - (1-k1^2)^(1/4)) / (2*(1 + (1-k1^2)^(1/4))) without cancellation:
        k1p = math.sqrt(1.0 - k1 * k1)
        sk1p = math.sqrt(k1p)
        u1 = (k1 * k1) / (2.0 * (1.0 + k1p) * (1.0 + sk1p) ** 2)
    q1 = u1 + 2.0 * u1**5 + 15.0 * u1**9 + 150.0 * u1**13
    q = q1 ** (1.0 / N_ord)

    # Antoniou Eq. (5.43)-(5.55) / theta-series analog poles and zeros (normalized so wp = sqrt(k), ws = 1/sqrt(k), OR wp = 1!)
    # Let's compute k from q:
    num = 1.0 + sum(q ** (m * (m + 1)) for m in range(1, q_terms + 1))
    den = 1.0 + sum(2.0 * (q ** (m * m)) for m in range(1, q_terms + 1))
    k = 4.0 * math.sqrt(q) * (num / den) ** 2

    # In Antoniou's notation:
    # Lambda = (1 / (2*N)) * ln((10^(Rp/20) + 1) / (10^(Rp/20) - 1))
    # Wait: 10^(Rp/20) = sqrt(1 + ep^2)!
    # Let's check exact relation:
    # sigma_0 = |2 * q^(1/4) * sum_{m=0}^inf (-1)^m q^(m(m+1)) sinh((2m+1)*Lambda) / (1 + 2*sum_{m=1}^inf (-1)^m q^(m^2) cosh(2*m*Lambda))|
    # Wait: in Antoniou, wp = sqrt(k), so divide by sqrt(k) to normalize passband edge to 1.0!
    D = 10.0 ** (Rp / 20.0)
    Lam = math.log((D + 1.0) / (D - 1.0)) / (2.0 * N_ord)

    s_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * Lam) for m in range(q_terms))
    s_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * Lam) for m in range(1, q_terms + 1))
    sigma0 = abs(2.0 * (q ** 0.25) * s_num / s_den)
    W = math.sqrt((1.0 + k * sigma0 * sigma0) * (1.0 + sigma0 * sigma0 / k))

    # Analog prototype (normalized to passband edge = 1.0, i.e. divide Antoniou's s by sqrt(k)!):
    sk = math.sqrt(k)
    p_real = -sigma0 / sk

    # Complex conjugate sections i = 1..3 (mu = i for odd N):
    pairs = []
    for i in range(1, (N_ord - 1) // 2 + 1):
        mu = float(i)
        ang = mu * math.pi / N_ord
        o_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * ang) for m in range(q_terms))
        o_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * ang) for m in range(1, q_terms + 1))
        Omega_i = 2.0 * (q ** 0.25) * o_num / o_den
        V_i = math.sqrt((1.0 - k * Omega_i * Omega_i) * (1.0 - Omega_i * Omega_i / k))
        # Antoniou Eq: A_0i = 1 / Omega_i^2 (zero at +-j / Omega_i) -> normalized by sqrt(k): wz = 1 / (Omega_i * sk)
        # Pole: s_i = (-sigma0 * V_i +- j * Omega_i * W) / (1 + sigma0^2 * Omega_i^2) -> normalized by sk!
        denom = 1.0 + (sigma0 * Omega_i) ** 2
        pr = (-sigma0 * V_i / denom) / sk
        pi_ = (Omega_i * W / denom) / sk
        wz = (1.0 / Omega_i) / sk
        pairs.append((complex(pr, pi_), wz))

    # Bilinear transform with prewarped w = tan(pi * fc / fs)
    w = math.tan(math.pi * fc / fs)
    w2 = w * w
    secs = []
    # s0: 1st-order
    p0 = -p_real
    wp0 = w * p0
    d0 = 1.0 + wp0
    b0_0 = wp0 / d0
    a1_0 = (wp0 - 1.0) / d0
    secs.append((b0_0, b0_0, 0.0, a1_0, 0.0))
    for sp, wz in pairs:
        c1 = -2.0 * sp.real
        c0 = sp.real * sp.real + sp.imag * sp.imag
        wz2 = wz * wz
        g = c0 / wz2
        wwz2 = w2 * wz2; wc1 = w * c1; wc0 = w2 * c0
        den0 = 1.0 + wc1 + wc0
        b0j = g * (1.0 + wwz2) / den0
        b1j = g * 2.0 * (wwz2 - 1.0) / den0
        a1j = 2.0 * (wc0 - 1.0) / den0
        a2j = (1.0 - wc1 + wc0) / den0
        secs.append((b0j, b1j, b0j, a1j, a2j))
    return k, secs


def main():
    # Compare Antoniou (exact u vs naive u) against scipy!
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    k_ex, secs_ex = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=False)
    k_nv, secs_nv = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True)

    print("=== 1. Verify Antoniou exact matches scipy to ~1e-15 ===")
    for i in range(4):
        s = secs_ex[i]
        b1_ex = s[1] / s[0]
        b1_sc = sos_sc[i, 1] / sos_sc[i, 0]
        print(f"  s{i}: b1 diff={b1_ex - b1_sc:+.3e} | a1 diff={s[3] - sos_sc[i, 4]:+.3e} | a2 diff={s[4] - sos_sc[i, 5]:+.3e}")
    g_ex = math.prod(s[0] for s in secs_ex)
    g_nv = math.prod(s[0] for s in secs_nv)
    print(f"  g_ex = {g_ex:.12e} ({f32hex(g_ex)}) vs scipy {sos_sc[0,0]:.12e} ({f32hex(sos_sc[0,0])})")
    print(f"  g_nv = {g_nv:.12e} ({f32hex(g_nv)}) vs oracle 2.0610585e-5 ({f32hex(2.0610585e-5)}, ulp={ulp_diff(g_nv, 2.0610585e-5):+d})")

    # Test on impulse AND white noise (bs=1, 4, 512) AND system_sounds (Mon=2, bs=512)!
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
    m2_4 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl4 = run_t3(lib_bq, lp4, xm, 4)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

    s_imp = array.array("f", [0.0] * (128 * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    xm_i = array.array("f", [0.0] * 128); xm_i[0] = 1.0
    yl_i = run_t3(lib_bq, lp4, xm_i, 1)
    up_i = array.array("f", [0.0] * 128)
    for k in range(0, 128, 6): up_i[k] = f32(6.0 * yl_i[k])

    def to_f32_secs(secs_d, mode):
        g_tot = math.prod(s[0] for s in secs_d)
        if mode == "unity_DC":
            return [tuple(f32(v) for v in s) for s in secs_d]
        elif mode == "all_on_s0":
            out = [(f32(g_tot), f32(g_tot), f32(0.0), f32(secs_d[0][3]), f32(0.0))]
            for s in secs_d[1:]:
                out.append((f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])))
            return out
        elif mode == "all_on_s3":
            out = [(f32(1.0), f32(1.0), f32(0.0), f32(secs_d[0][3]), f32(0.0))]
            for idx, s in enumerate(secs_d[1:], start=1):
                if idx == 3:
                    out.append((f32(g_tot), f32(g_tot * s[1] / s[0]), f32(g_tot), f32(s[3]), f32(s[4])))
                else:
                    out.append((f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])))
            return out
        elif mode == "eq_g":
            g4 = g_tot ** 0.25
            out = [(f32(g4), f32(g4), f32(0.0), f32(secs_d[0][3]), f32(0.0))]
            for s in secs_d[1:]:
                out.append((f32(g4), f32(g4 * s[1] / s[0]), f32(g4), f32(s[3]), f32(s[4])))
            return out

    print("\n=== 2. Test Antoniou NAIVE-u vs EXACT-u across scalings & perms! ===")
    for tag, sd in [("EXACT-u", secs_ex), ("NAIVE-u", secs_nv)]:
        for mode in ("unity_DC", "all_on_s0", "all_on_s3", "eq_g"):
            sf = to_f32_secs(sd, mode)
            for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (1, 2, 3, 0), (3, 1, 2, 0), (0, 3, 2, 1)]:
                cand = [sf[i] for i in perm]
                qi = run_t3(lib_bq, cand, up_i, 1)
                q1 = run_t3(lib_bq, cand, up1, 1)
                q4 = run_t3(lib_bq, cand, up4, 4)
                q5 = run_t3(lib_bq, cand, up5, 512)
                st_i = oracle.compare_f32(m2_imp, qi)
                st_1 = oracle.compare_f32(m2_1, q1)
                st_4 = oracle.compare_f32(m2_4, q4)
                st_5 = oracle.compare_f32(m2_5, q5)
                if st_5["snr_db"] > 119.0 or st_1["snr_db"] > 121.0 or st_i["snr_db"] > 125.0:
                    print(
                        f"  {tag:7s} {mode:9s} {perm}: imp={st_i['snr_db']:6.2f} (u0..5={[ulp_diff(qi[k], m2_imp[k]) for k in range(6)]}) | "
                        f"bs1={st_1['snr_db']:6.2f} (u={st_1['max_ulp']:5d}) bs4={st_4['snr_db']:6.2f} bs512={st_5['snr_db']:6.2f} (u={st_5['max_ulp']:5d})"
                    )

    # Also check how many ULPs NAIVE-u differs from EXACT-u on every section coeff!
    print("\n=== 3. Coeff ULP diffs: NAIVE-u vs EXACT-u ===")
    for i in range(4):
        se = secs_ex[i]; sn = secs_nv[i]
        print(
            f"  s{i}: b0_ulp={ulp_diff(sn[0], se[0]):+3d} b1_ulp={ulp_diff(sn[1]/sn[0], se[1]/se[0]):+3d} "
            f"a1_ulp={ulp_diff(sn[3], se[3]):+3d} a2_ulp={ulp_diff(sn[4], se[4]):+3d}"
        )


if __name__ == "__main__":
    main()
