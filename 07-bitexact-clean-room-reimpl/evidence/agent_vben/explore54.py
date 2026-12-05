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


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    N = 1800
    K = N // 6
    imp = array.array("f", [6.0] + [0.0] * (N - 1))
    h_ai = np.array(run_t3(lib, ell7, imp, 512), dtype=np.float64)

    # First check why Test 1 (amp=0.0005, NLD=1) had SNR=102.8 dB instead of 140 dB!
    s_tiny = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.0005 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_tiny[2 * i] = v; s_tiny[2 * i + 1] = v
    m0_t = np.array(run_mon3(s_tiny, 0), dtype=np.float64)
    m1_t = np.array(run_mon3(s_tiny, 1), dtype=np.float64)
    diff_t = m1_t - 0.4 * m0_t
    print("=== Test 1 residual m1 - 0.4*m0 (amp=0.0005, NLD=1) ===")
    for n in range(0, 600, 60):
        print(f"  n={n:3d}: m0={m0_t[n]:+.6e}  diff={diff_t[n]:+.6e}  ratio={m1_t[n]/m0_t[n] if abs(m0_t[n])>1e-12 else 0:.8f}")
    print(f"  max |diff| at n={np.argmax(np.abs(diff_t))}: {np.max(np.abs(diff_t)):.4e}, m0={m0_t[np.argmax(np.abs(diff_t))]:.4e}")
    # Also check DC component of diff_t!
    print(f"  mean(diff_t) = {np.mean(diff_t):+.4e}, mean(m0_t) = {np.mean(m0_t):+.4e}, mean(m1_t) = {np.mean(m1_t):+.4e}")

    # Now re-run Deconv on 60 Hz amp=0.004 with PROPERLY SCALED lam!
    s60 = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v
        xm[i] = v
    m0 = np.array(run_mon3(s60, 0), dtype=np.float64)
    m1 = np.array(run_mon3(s60, 1), dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = np.array([y_lp[6 * k] for k in range(K)], dtype=np.float64)
    hp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2
    lp_8k = butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    bp_8k = hp_8k + lp_8k
    v_8k = array.array("f", [abs(float(x)) for x in y_8k])
    w0_8k = np.array(run_t3(lib, bp_8k, v_8k, 512), dtype=np.float64)

    # Build A for ALL 4 placements!
    def build_A(pl):
        if pl == "post_BP":
            A = np.zeros((N, K), dtype=np.float64)
            for k in range(K):
                A[6 * k:, k] = h_ai[:N - 6 * k] * w0_8k[k]
            return A
        elif pl == "pre_BP":
            imp_k = array.array("f", [1.0] + [0.0] * (K - 1))
            h_f = run_t3(lib, bp_8k, imp_k, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = float(6.0 * h_f[k])
            h_tot = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
            A = np.zeros((N, K), dtype=np.float64)
            for k in range(K):
                A[6 * k:, k] = h_tot[:N - 6 * k] * abs(y_8k[k])
            return A
        elif pl == "mid_HP_LP":
            wh = np.array(run_t3(lib, hp_8k, v_8k, 512), dtype=np.float64)
            imp_k = array.array("f", [1.0] + [0.0] * (K - 1))
            h_f = run_t3(lib, lp_8k, imp_k, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = float(6.0 * h_f[k])
            h_tot = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
            A = np.zeros((N, K), dtype=np.float64)
            for k in range(K):
                A[6 * k:, k] = h_tot[:N - 6 * k] * wh[k]
            return A
        elif pl == "mid_LP_HP":
            wl = np.array(run_t3(lib, lp_8k, v_8k, 512), dtype=np.float64)
            imp_k = array.array("f", [1.0] + [0.0] * (K - 1))
            h_f = run_t3(lib, hp_8k, imp_k, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = float(6.0 * h_f[k])
            h_tot = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
            A = np.zeros((N, K), dtype=np.float64)
            for k in range(K):
                A[6 * k:, k] = h_tot[:N - 6 * k] * wl[k]
            return A

    D2 = np.zeros((K - 2, K), dtype=np.float64)
    for k in range(K - 2):
        D2[k, k] = 1.0; D2[k, k + 1] = -2.0; D2[k, k + 2] = 1.0

    print("\n=== Deconv across ALL 4 placements with properly scaled lam ===")
    best_g = {}
    for pl in ("post_BP", "pre_BP", "mid_HP_LP", "mid_LP_HP"):
        A = build_A(pl)
        scale = np.mean(np.sum(A**2, axis=0))
        ATA = A.T @ A
        ATb = A.T @ m1
        snrs = []
        for rel in (1e-2, 1e-4, 1e-6, 1e-8):
            g = np.linalg.solve(ATA + (rel * scale) * (D2.T @ D2), ATb)
            r = m1 - A @ g
            snr = 10 * np.log10(np.sum(m1**2) / np.sum(r**2))
            snrs.append(f"{rel:.0e}:{snr:.1f}dB")
            if rel == 1e-4:
                best_g[pl] = g
        print(f"  {pl:10s}: " + "  ".join(snrs))

    print("\n=== Recovered g[k] at k=18..65 for post_BP vs pre_BP vs mid_HP_LP vs mid_LP_HP ===")
    for k in range(18, 65):
        print(f"  k={k:2d} y={y_8k[k]:.5f}: post={best_g['post_BP'][k]:+.5f}  pre={best_g['pre_BP'][k]:+.5f}  hp_lp={best_g['mid_HP_LP'][k]:+.5f}  lp_hp={best_g['mid_LP_HP'][k]:+.5f}")


if __name__ == "__main__":
    main()
