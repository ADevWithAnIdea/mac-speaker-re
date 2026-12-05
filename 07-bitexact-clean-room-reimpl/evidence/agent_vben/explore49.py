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


def probe_env(freq_hz, amp, start_k8, N=1800):
    sr = 48000
    K = N // 6
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    h_ai = np.array(run_t3(lib, ell7, array.array("f", [6.0] + [0.0] * (N - 1)), 512), dtype=np.float64)

    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    n0 = start_k8 * 6
    for i in range(n0, N):
        v = amp * math.sin(2.0 * math.pi * freq_hz * (i - n0) / sr)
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

    A = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        A[6 * k:, k] = h_ai[:N - 6 * k] * (400.0 * w0_8k[k])
    D2 = np.zeros((K - 2, K))
    for k in range(K - 2):
        D2[k, k] = 1.0; D2[k, k + 1] = -2.0; D2[k, k + 2] = 1.0
    env = np.linalg.solve(A.T @ A + 1e-13 * (D2.T @ D2), A.T @ m1)
    return y_8k, w0_8k, env


def main():
    print("=== 1. Check 60Hz amp=0.004 with start_k8 = 0 vs start_k8 = 10 vs start_k8 = 20 ===")
    for sk in (0, 10, 20):
        y8, w0, env = probe_env(60.0, 0.004, sk)
        print(f"  --- start_k8 = {sk} ---")
        for k in range(sk + 20, sk + 68, 2):
            print(f"    k={k:3d} (dk={k-sk:2d}): |y8|={abs(y8[k]):.6f} w0={w0[k]:+.3e} env={env[k]:.7f}")

    print("\n=== 2. Check 150Hz amp=0.004 (different zero crossings!) ===")
    y8, w0, env = probe_env(150.0, 0.004, 0)
    for k in range(10, 60):
        print(f"    k={k:3d}: |y8|={abs(y8[k]):.6f} w0={w0[k]:+.3e} env={env[k]:.7f}")


if __name__ == "__main__":
    main()
