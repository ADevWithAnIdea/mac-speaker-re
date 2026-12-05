import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm
from explore33 import butt_lp_exact
from explore36 import butt_sos_bg

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=2.0, p5=2.0, p6=2.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    # Impulse response of 6 * H_AI at 48 kHz
    N = 1800
    K = N // 6
    imp = array.array("f", [6.0] + [0.0] * (N - 1))
    h_ai = np.array(run_t3(lib, ell7, imp, 512), dtype=np.float64)

    # Test 1: Use p3=2 (LR2 LP), p5=2, p6=2 (LR2 BP), DC step = 0.004, causal delta probe with eps=0.5!
    # Wait: first check h_lp[0] for p3=2, fc=230 Hz
    s_imp = array.array("f", [0.0] * (128 * 2))
    s_imp[0] = 1.0; s_imp[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 2.0)
    ]), 2)[0]
    m3_imp = run_mon3(s_imp, 0, nld=1.0, fc=230.0, p3=2.0, p5=2.0, p6=2.0)
    print(f"p3=2,p5=2,p6=2: Mon2 imp[0]={m2_imp[0]:.6e}, Mon3 imp[0]={m3_imp[0]:.6e}")

    # Wait: even better! Use 1-pole LP (p3=1 -> Butt1*Butt1 = LR2)! Let's check p3=1 vs p3=2:
    # Actually let's use exact regularized deconvolution of m1 = H_AI(w0 * g_tot) for 60 Hz amp=0.004!
    # Wait: w0_8k is KNOWN! Let's build the exact matrix M[n, k] = h_ai[n - 6*k] * w0_8k[k]!
    # Then m1 = M @ g_tot! Since g_tot is SMOOTH (lowpass envelope!), Tikhonov on D2 @ g_tot recovers g_tot[k] cleanly!
    # AND let's ALSO check direct causal perturbation on DC step with p3=2, eps=5.0 (perturbs y_8k by ~0.001? Wait check h_lp[0]!)
    h_lp0 = m2_imp[0] / h_ai[0]
    print(f"p3=2: h_lp[0] = {h_lp0:.6e} (vs p3=4: 4.92e-8)")

    # So with p3=2, eps=0.001 perturbs y_8k[k] by 2.2e-7, and Mon3 dm0[6k] = 0.001 * m3_imp[0] ~ 2e-13?
    # Wait: what is m3_imp[0]? Let's see from output. Meanwhile let's also do direct exact solve for g_tot[k] on 60 Hz!
    s60 = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v
        xm[i] = v

    m0 = np.array(run_mon3(s60, 0, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0), dtype=np.float64)
    m1 = np.array(run_mon3(s60, 1, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0), dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = np.array([y_lp[6 * k] for k in range(K)], dtype=np.float64)
    bp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2 + butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    v_8k = array.array("f", [abs(float(x)) for x in y_8k])
    w0_8k = np.array(run_t3(lib, bp_8k, v_8k, 512), dtype=np.float64)

    # First check our model of m0:
    up0 = array.array("f", [0.0] * N)
    for k in range(K): up0[6 * k] = float(6.0 * w0_8k[k])
    m0_pred = np.array(run_t3(lib, ell7, up0, 512), dtype=np.float64)
    snr0 = 10 * np.log10(np.sum(m0**2) / np.sum((m0 - m0_pred)**2))
    print(f"m0 model SNR = {snr0:.2f} dB")

    # Build exact matrix A[n, k] = h_ai[n - 6*k] * w0_8k[k] for n >= 6*k
    A = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        A[6 * k:, k] = h_ai[:N - 6 * k] * w0_8k[k]

    # Solve min ||A g - m1||^2 + lam ||D2 g||^2 for g[0..K-1], with g[0..21] = 0.4
    D2 = np.zeros((K - 2, K), dtype=np.float64)
    for k in range(K - 2):
        D2[k, k] = 1.0; D2[k, k + 1] = -2.0; D2[k, k + 2] = 1.0
    for lam in (1e-12, 1e-10, 1e-8):
        ATA = A.T @ A + lam * (D2.T @ D2)
        ATb = A.T @ m1
        g = np.linalg.solve(ATA, ATb)
        resid = m1 - A @ g
        snr = 10 * np.log10(np.sum(m1**2) / np.sum(resid**2))
        print(f"Deconv (post_BP) lam={lam:.0e}: fit SNR = {snr:.2f} dB")
        if lam == 1e-10:
            g_post = g

    # ALSO test pre_BP! Build A_pre[n, k] = impulse response of (H_AI o upsamp6 o BP_8k) applied to v_8k[k]*e_k!
    imp_bp = array.array("f", [1.0] + [0.0] * (K - 1))
    h_bp = np.array(run_t3(lib, bp_8k, imp_bp, 512), dtype=np.float64)
    up_bp = array.array("f", [0.0] * N)
    for k in range(K): up_bp[6 * k] = float(6.0 * h_bp[k])
    h_bp_ai = np.array(run_t3(lib, ell7, up_bp, 512), dtype=np.float64)
    A_pre = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        A_pre[6 * k:, k] = h_bp_ai[:N - 6 * k] * abs(y_8k[k])
    for lam in (1e-12, 1e-10, 1e-8):
        g_pre = np.linalg.solve(A_pre.T @ A_pre + lam * (D2.T @ D2), A_pre.T @ m1)
        resid = m1 - A_pre @ g_pre
        snr = 10 * np.log10(np.sum(m1**2) / np.sum(resid**2))
        print(f"Deconv (pre_BP)  lam={lam:.0e}: fit SNR = {snr:.2f} dB")

    print("\n=== Recovered g_post[k] and env_in[k] = g_post[k]/400 for k=18..100 ===")
    for k in range(18, 105):
        print(f"  k={k:3d}: y_8k={y_8k[k]:+.6f}  w0={w0_8k[k]:+.6e}  g={g_post[k]:.6f}  env={g_post[k]/400.0:.7f}")


if __name__ == "__main__":
    main()
