import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, sosfilt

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
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


def main():
    # Get exact oracle h[0..5] from impulse at fc=230, p3=4
    N = 64
    s_imp = array.array("f", [0.0] * (N * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    xm = array.array("f", [0.0] * N); xm[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl = run_t3(lib_bq, lp4, xm, 1)
    u0 = float(f32(6.0 * yl[0]))
    h_ora = np.array([m2[k] / u0 for k in range(6)], dtype=np.float64)

    imp6 = np.zeros(6); imp6[0] = 1.0
    h_sc = sosfilt(ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos"), imp6)
    rel_ora = (h_ora - h_sc) / h_sc * 1e6
    print("Oracle rel diff vs scipy (ppm) on h[0..5]:", [round(x, 4) for x in rel_ora])

    # 1. Compute Jacobians of h[0..5]/h_sc w.r.t. Rp, Rs, fp!
    dRp = 1e-4; dRs = 1e-2; dfp = 1e-2
    J_Rp = (sosfilt(ellip(7, 1.0 + dRp, 100.0, 1.0 / 12.0, output="sos"), imp6) - h_sc) / h_sc / dRp
    J_Rs = (sosfilt(ellip(7, 1.0, 100.0 + dRs, 1.0 / 12.0, output="sos"), imp6) - h_sc) / h_sc / dRs
    J_fp = (sosfilt(ellip(7, 1.0, 100.0, (2000.0 + dfp) / 24000.0, output="sos"), imp6) - h_sc) / h_sc / dfp
    print("  d(rel)/dRp (per 1 dB):  ", [round(x, 4) for x in J_Rp])
    print("  d(rel)/dRs (per 1 dB):  ", [round(x, 4) for x in J_Rs])
    print("  d(rel)/dfp (per 1 Hz):  ", [round(x, 6) for x in J_fp])
    # Fit [dRp, dRs, dfp] to rel_ora * 1e-6!
    J = np.column_stack([J_Rp, J_Rs, J_fp])
    sol, _, _, _ = np.linalg.lstsq(J, rel_ora * 1e-6, rcond=None)
    pred = J @ sol * 1e6
    print(f"  Best (dRp, dRs, dfp) for h[0..5]: dRp={sol[0]:+.4e}, dRs={sol[1]:+.4e}, dfp={sol[2]:+.4e}")
    print(f"  Predicted rel (ppm): {[round(x, 4) for x in pred]}")

    # 2. Check float32 elliptic eps_p, eps_s, k1, k!
    ep_d = math.sqrt(10.0 ** 0.1 - 1.0)
    es_d = math.sqrt(10.0 ** 10.0 - 1.0)
    ep_f = math.sqrt(f32(f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(0.1))) - 1.0))
    es_f = math.sqrt(f32(f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(10.0))) - 1.0))
    print(f"\n=== Float32 eps_p / eps_s ===")
    print(f"  ep_d = {ep_d:.10f}, ep_f = {ep_f:.10f} (rel={(ep_f-ep_d)/ep_d*1e6:+.4f} ppm)")
    print(f"  es_d = {es_d:.10f}, es_f = {es_f:.10f} (rel={(es_f-es_d)/es_d*1e6:+.4f} ppm)")

    # 3. Check What if H_AI is NOT designed from (Rp=1, Rs=100, fp=2000),
    #    WAIT: what if H_AI is designed from (fs_stop = ..., OR attenuation in linear gain, OR ripple in linear gain, OR dB = 20*log10(0.89125)!!)?
    #    Check exact linear values corresponding to sol!
    #    10^(-1/20) = 0.891250938...
    #    What if Rp = -20*log10(0.89125) = 1.00000914 dB?
    #    What if Rp = 1.0 dB, Rs = 100.0 dB, and what about 1/sqrt(1+eps^2) = 0.89125?
    for name, rp, rs, fp in [
        ("exact (1, 100, 2000)", 1.0, 100.0, 2000.0),
        ("Rp=f32 powf(10,0.1)", 10*math.log10(1.0 + ep_f**2), 100.0, 2000.0),
        ("Rs=f32 powf(10,10)", 1.0, 10*math.log10(1.0 + es_f**2), 2000.0),
        ("both f32 powf", 10*math.log10(1.0 + ep_f**2), 10*math.log10(1.0 + es_f**2), 2000.0),
        ("Rp from 0.89125", -20*math.log10(0.89125), 100.0, 2000.0),
        ("Rs=99.9999 (es=1e5)", 1.0, 10*math.log10(1.0 + 1e10), 2000.0),
        ("fp=2000.0001", 1.0, 100.0, 2000.0001),
        ("fp=2000*(1+5e-8)", 1.0, 100.0, 2000.0 * (1 + 5e-8)),
        ("k1=ep/1e5 (no -1)", 1.0, 10*math.log10(1.0 + 1e10), 2000.0),
    ]:
        h = sosfilt(ellip(7, rp, rs, fp / 24000.0, output="sos"), imp6)
        r = (h - h_sc) / h_sc * 1e6
        print(f"  {name:24s}: h0_ulp_vs_ora={ulp_diff(h[0], h_ora[0]):+4d} | rel_vs_sc(ppm)={[round(x, 4) for x in r]}")

    # 4. CHECK SOMETHING HUGE: What if H_AI in oracle is designed by Orfanidis (2006)
    #    using EXACTLY M=1,2,3,4,5,6 Landen iterations (or 1-term/2-term nome q approximation:
    #    q = u + 2*u^5 + 15*u^9 + 150*u^13, where u = (1 - sqrt(k')) / (2*(1 + sqrt(k')))!!)?
    #    In Orfanidis / Parks-Burrus / MATLAB ellipk / Digital Filter Design (Parks & Burrus 1987):
    #    WAIT A SECOND! Check k from nome q_1 = (k1/4)^... with N=7!!
    def orfanidis_ellip(N_ord, Rp, Rs, fc_norm, n_landen=6, use_f32=False, nome_terms=4):
        F = f32 if use_f32 else float
        ep = F(math.sqrt(F(10.0 ** (Rp / 10.0) - 1.0)))
        es = F(math.sqrt(F(10.0 ** (Rs / 10.0) - 1.0)))
        k1 = F(ep / es)
        # Landen sequence for k1 -> k1p = sqrt(1 - k1^2)
        k1p = F(math.sqrt(F(1.0 - F(k1 * k1))))
        # Wait: in float32, 1.0 - k1^2 = 1.0 - 2.589e-11 == 1.0f!!
        # Let's check exact nome formula from Orfanidis (Eq. 40):
        # k1 = ep / es; k1p = sqrt(1 - k1^2);
        # Or Landen on k1 directly: v_{n} = (k_{n-1} / (1 + sqrt(1 - k_{n-1}^2)))^2
        # For k1 = 5.088e-6, k = ellipdeg(N, k1)!
        # Using nome q1 = (k1/4)^2 * ...? No, q = q1^(1/N)!!
        # Wait: in Parks-Burrus / Orfanidis, ellipdeg(N, k1) uses Landen transformation on k1p:
        # Let's compute K(k1)/K(k1p) via AGM in f64 vs f32, or nome approximation!
        # Exact K(k1p)/K(k1) -> q1 = exp(-pi * K(k1p)/K(k1)) -> wait: for small k1,
        # q1 ≈ (k1/4)^2 + ...? Wait: k' = k1p ≈ 1, so k = k1 ≈ 5e-6 -> q1 = exp(-pi * K'(k1)/K(k1))!
        # Let's use the exact theta series for k from q = q1^(1/N):
        # Compute k1p's Landen sequence (which shrinks fast!)
        # Actually let's test the classic 1-term / 2-term nome formula for q from k1:
        # u1 = (1 - sqrt(k1p)) / (2*(1 + sqrt(k1p)))  <-- FOR k1=5e-6, in f32 sqrt(k1p)=1 so u1=0!
        # Wait: in f64, 1 - sqrt(k1p) ≈ k1^2 / 4 = 6.47e-12!
        # What if someone used the classic textbook formula q = (k1/4)^2 / ...? No, wait:
        # q1 = exp(-pi * K(k1p)/K(k1))? No, K(k1p) = pi/2 * (1 + k1^2/4 + ...) -> NO, K(0) = pi/2, K(1) = inf!
        # So for small k1, K(k1) ≈ pi/2, K(k1p) ≈ ln(4/k1)!
        # So q1 = exp(-pi * K(k1p)/K(k1)) ≈ (k1 / 4)^2? No: exp(-2 * ln(4/k1)) = (k1/4)^2!
        # Let's test k from q = (k1/4)^(2/N) (leading asymptotic!) vs exact!
        q1_asym = (k1 / 4.0) ** 2
        q_asym = q1_asym ** (1.0 / N_ord)
        # k = 4 * sqrt(q) * ((1 + q^2 + q^6 + ...)/(1 + 2*q + 2*q^4 + ...))^2
        def k_from_q(q, nterms):
            num = 1.0
            den = 1.0
            for m in range(1, nterms + 1):
                num += q ** (m * (m + 1))
                den += 2.0 * (q ** (m * m))
            return 4.0 * math.sqrt(q) * (num / den) ** 2
        return k_from_q(q_asym, nome_terms)

    # Check scipy's exact k vs asymptotic k_from_q!
    from scipy.special import ellipk
    ep_d = math.sqrt(10.0 ** 0.1 - 1.0)
    es_d = math.sqrt(10.0 ** 10.0 - 1.0)
    k1_d = ep_d / es_d
    # Exact k from scipy ellipap
    z_sc, p_sc, k_sc = ellipap(7, 1.0, 100.0)
    # Wait: in analog prototype, selectivity k = 1 / ws!
    # Check what k_asym gives vs scipy's k!
    print("\n=== 4. Check asymptotic / truncated elliptic selectivity k ===")
    # True k from exact AGM:
    q1_ex = math.exp(-math.pi * ellipk(1.0 - k1_d**2) / ellipk(k1_d**2))
    q_ex = q1_ex ** (1.0 / 7.0)
    def k_from_q(q, nterms):
        num = 1.0; den = 1.0
        for m in range(1, nterms + 1):
            num += q ** (m * (m + 1))
            den += 2.0 * (q ** (m * m))
        return 4.0 * math.sqrt(q) * (num / den) ** 2
    k_ex = k_from_q(q_ex, 10)
    print(f"  exact q_ex = {q_ex:.12f}, k_ex = {k_ex:.12f}")
    for nt in [1, 2, 3, 4]:
        kt = k_from_q(q_ex, nt)
        print(f"  nterms={nt} (exact q): k={kt:.12f}, rel_diff={(kt-k_ex)/k_ex*1e6:+.4f} ppm")
    for nt in [1, 2, 3, 4]:
        kt = orfanidis_ellip(7, 1.0, 100.0, 1/12, nome_terms=nt)
        print(f"  nterms={nt} (asym q1): k={kt:.12f}, rel_diff={(kt-k_ex)/k_ex*1e6:+.4f} ppm")


if __name__ == "__main__":
    main()
