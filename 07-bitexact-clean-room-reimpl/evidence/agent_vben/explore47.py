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


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)

    # 1. Compute exact h_ai[0..511]
    N_ir = 512
    h_ai = np.array(run_t3(lib, ell7, array.array("f", [6.0] + [0.0] * (N_ir - 1)), 512), dtype=np.float64)

    # 2. Generate a clean 60Hz sine amp=0.004 (N=1800 -> K=300 @ 8kHz), p3=4 fc=230 p5=4 p6=4 NLD=1
    N = 1800
    K = N // 6
    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
        xm[i] = v

    m1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = np.array([y_lp[i] for i in range(0, N, 6)], dtype=np.float64)
    bp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2 + butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    w0_8k = np.array(run_t3(lib, bp_8k, array.array("f", [abs(x) for x in y_8k]), 512), dtype=np.float64)

    # Build linear matrix A (N x K) such that m1 ≈ A @ env_in
    # where (A @ env)[n] = sum_k h_ai[n - 6*k] * (400 * w0_8k[k]) * env[k]
    A = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        scale = 400.0 * w0_8k[k]
        L_copy = min(N_ir, N - 6 * k)
        A[6 * k:6 * k + L_copy, k] = h_ai[:L_copy] * scale

    # Solve with tiny smoothness regularization ONLY where w0_8k is near zero!
    # Actually solve directly with tiny ridge 1e-18 on d2(env)
    D2 = np.zeros((K - 2, K))
    for k in range(K - 2):
        D2[k, k] = 1.0; D2[k, k + 1] = -2.0; D2[k, k + 2] = 1.0
    ATA = A.T @ A + 1e-12 * (D2.T @ D2)
    ATb = A.T @ m1
    env_est = np.linalg.solve(ATA, ATb)
    res = m1 - A @ env_est
    snr = 10.0 * np.log10(np.sum(m1**2) / np.sum(res**2))
    print(f"Deconvolved env_in fit SNR = {snr:.2f} dB!")

    print("\n=== Exact deconvolved env_in[k] vs |y_8k[k]| for k = 15..90 ===")
    pk = 0.001
    for k in range(15, 91):
        pk = max(pk, abs(y_8k[k]))
        if k <= 75 or k % 3 == 0:
            print(f"  k={k:3d}: |y8|={abs(y_8k[k]):.7f}  pk={pk:.7f}  env_est={env_est[k]:.7f}  d_env={env_est[k]-env_est[k-1]:+.7f}")

    # WAIT A SECOND! Test 2nd-order / 3rd-order / 4th-order / 1-pole / biquad directly on (pk -> env_est)!
    print("\n=== Fit exact AR(1) and AR(2) to env_est[k] driven by pk[k] on k = 20..85! ===")
    pks = np.maximum.accumulate(np.maximum(0.001, np.abs(y_8k)))
    # Fit env[k] = c1*env[k-1] + c2*env[k-2] + b0*pk[k] + b1*pk[k-1] + b2*pk[k-2]
    rows = []
    tgts = []
    for k in range(25, 85):
        rows.append([env_est[k - 1], env_est[k - 2], pks[k], pks[k - 1]])
        tgts.append(env_est[k])
    M_ls = np.array(rows)
    y_ls = np.array(tgts)
    coef, _, _, _ = np.linalg.lstsq(M_ls, y_ls, rcond=None)
    pred_ls = M_ls @ coef
    print(f"  AR2(env) + MA1(pk): c1={coef[0]:.7f} c2={coef[1]:.7f} b0={coef[2]:.7f} b1={coef[3]:.7f} | sum={sum(coef):.7f} | max_err={np.max(np.abs(y_ls-pred_ls)):.3e}")

    # Also test AR1: env[k] = c1*env[k-1] + (1-c1)*pk[k] (or pk[k-1] or |y8[k]|!)
    for name, drv in [("pk[k]", pks), ("|y8[k]|", np.abs(y_8k))]:
        rows1 = [[env_est[k - 1], drv[k]] for k in range(25, 85)]
        c1, _, _, _ = np.linalg.lstsq(np.array(rows1), y_ls, rcond=None)
        e1 = np.max(np.abs(y_ls - np.array(rows1) @ c1))
        print(f"  AR1({name:7s}): a={c1[0]:.7f} b={c1[1]:.7f} sum={sum(c1):.7f} max_err={e1:.3e}")

    # ALSO CHECK: What if env_in is driven by **48 kHz** |y_lp| instead of 8 kHz |y_8k|?!
    # Wait: test AR2 with pure pk[k] (no pk[k-1])!
    rows2 = [[env_est[k - 1], env_est[k - 2], pks[k]] for k in range(25, 85)]
    c2, _, _, _ = np.linalg.lstsq(np.array(rows2), y_ls, rcond=None)
    e2 = np.max(np.abs(y_ls - np.array(rows2) @ c2))
    print(f"  AR2(pk[k] only): c1={c2[0]:.7f} c2={c2[1]:.7f} b0={c2[2]:.7f} sum={sum(c2):.7f} max_err={e2:.3e}")
    # Roots of z^2 - c1*z - c2 = 0:
    rts = np.roots([1.0, -c2[0], -c2[1]])
    print(f"    AR2 roots: {rts}")


if __name__ == "__main__":
    main()
