import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls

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


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def solve_monotone_g(A, y, g0=0.4):
    """Solve min ||A g - y||^2 s.t. g[k] = g0 + sum_{j<=k} dg[j], dg >= 0."""
    # g = g0*1 + L @ dg where L is lower triangular of 1s
    N, K = A.shape
    rhs = y - g0 * np.sum(A, axis=1)
    AL = np.cumsum(A[:, ::-1], axis=1)[:, ::-1]  # AL[:, j] = sum_{k>=j} A[:, k]
    dg, _ = nnls(AL, rhs)
    g = g0 + np.cumsum(dg)
    resid = y - A @ g
    snr = 10.0 * np.log10(np.sum(y**2) / max(np.sum(resid**2), 1e-30))
    return g, snr


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    N = 900   # K = 150 (18.75 ms, well inside 500ms hold -> g MUST be monotonically non-decreasing!)
    K = N // 6
    imp = array.array("f", [6.0] + [0.0] * (N - 1))
    h_ai = np.array(run_t3(lib, ell7, imp, 512), dtype=np.float64)

    s60 = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v
        xm[i] = v

    m1 = np.array(run_mon3(s60, 1, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0), dtype=np.float64)
    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = np.array([y_lp[6 * k] for k in range(K)], dtype=np.float64)
    v_8k = array.array("f", [abs(float(x)) for x in y_8k])

    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    # Test ALL placements: before_all, after_HP0, after_HP0+HP1, after_HP+LP0, after_all(post_BP),
    # AND also LP-first orderings: after_LP0, after_LP0+LP1, after_LP+HP0,
    # AND also post_H_AI (at 48 kHz, held constant for 6 samples)!
    slots = [
        ("pre_BP (before all)", [], hp1 + hp1 + lp1 + lp1),
        ("after_HP0", hp1, hp1 + lp1 + lp1),
        ("mid_HP_LP (after HP)", hp1 + hp1, lp1 + lp1),
        ("after_HP+LP0", hp1 + hp1 + lp1, lp1),
        ("post_BP (after all)", hp1 + hp1 + lp1 + lp1, []),
        ("after_LP0", lp1, lp1 + hp1 + hp1),
        ("mid_LP_HP (after LP)", lp1 + lp1, hp1 + hp1),
        ("after_LP+HP0", lp1 + lp1 + hp1, hp1),
    ]

    print("=== Monotonically non-decreasing g[k] fit across ALL filter slots (60 Hz amp=0.004, NLD=1) ===")
    best_g = {}
    for name, pre_sos, post_sos in slots:
        sig_pre = np.array(run_t3(lib, pre_sos, v_8k, 512) if pre_sos else v_8k, dtype=np.float64)
        imp_k = array.array("f", [1.0] + [0.0] * (K - 1))
        h_post = run_t3(lib, post_sos, imp_k, 512) if post_sos else imp_k
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = float(6.0 * h_post[k])
        h_tot = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
        A = np.zeros((N, K), dtype=np.float64)
        for k in range(K):
            A[6 * k:, k] = h_tot[:N - 6 * k] * sig_pre[k]
        g, snr = solve_monotone_g(A, m1, g0=0.4)
        best_g[name] = (g, snr)
        print(f"  {name:24s}: monotone fit SNR = {snr:6.2f} dB  (g[20]={g[20]:.4f}, g[30]={g[30]:.4f}, g[40]={g[40]:.4f}, g[60]={g[60]:.4f})")

    # Also test post_H_AI (piecewise constant over 6 samples at 48k)
    m0 = np.array(run_mon3(s60, 0, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0), dtype=np.float64)
    A_ai = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        A_ai[6 * k:6 * k + 6, k] = m0[6 * k:6 * k + 6]
    g_ai, snr_ai = solve_monotone_g(A_ai, m1, g0=0.4)
    print(f"  {'post_H_AI (48k)':24s}: monotone fit SNR = {snr_ai:6.2f} dB")

    # Print the winning slot's g[k] curve in detail!
    win_name = max(best_g, key=lambda k: best_g[k][1])
    g_win, snr_win = best_g[win_name]
    print(f"\n=== WINNER: {win_name} ({snr_win:.2f} dB) — env[k] = g[k]/400 vs y_8k[k] ===")
    for k in range(18, 65):
        print(f"  k={k:2d}: y_8k={y_8k[k]:.6f}  g={g_win[k]:.6f}  env={g_win[k]/400:.6f}  dg={g_win[k]-g_win[k-1]:.6f}")


if __name__ == "__main__":
    main()
