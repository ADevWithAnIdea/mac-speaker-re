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
    hp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2
    lp_8k = butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    bp_8k = hp_8k + lp_8k

    # Impulse responses at 48kHz for 3 placements of g_out!
    # Helper: compute column k of A by putting delta at k in 8kHz domain!
    def build_A(placement):
        # Compute IR of post-gain linear chain from 8kHz sample k to 48kHz output
        if placement == "post_BP":
            w_pre = np.array(run_t3(lib, bp_8k, array.array("f", [abs(x) for x in y_8k]), 512), dtype=np.float64)
            h_post = np.array(run_t3(lib, ell7, array.array("f", [6.0] + [0.0] * (N - 1)), 512), dtype=np.float64)
        elif placement == "pre_BP":
            w_pre = np.abs(y_8k)
            h_bp = run_t3(lib, bp_8k, array.array("f", [1.0] + [0.0] * (K - 1)), 512)
            up = array.array("f", [0.0]) * N
            for k in range(K): up[6 * k] = 6.0 * h_bp[k]
            h_post = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
        elif placement == "mid_HP_LP":
            w_pre = np.array(run_t3(lib, hp_8k, array.array("f", [abs(x) for x in y_8k]), 512), dtype=np.float64)
            h_lp = run_t3(lib, lp_8k, array.array("f", [1.0] + [0.0] * (K - 1)), 512)
            up = array.array("f", [0.0]) * N
            for k in range(K): up[6 * k] = 6.0 * h_lp[k]
            h_post = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
        elif placement == "mid_LP_HP":
            w_pre = np.array(run_t3(lib, lp_8k, array.array("f", [abs(x) for x in y_8k]), 512), dtype=np.float64)
            h_hp = run_t3(lib, hp_8k, array.array("f", [1.0] + [0.0] * (K - 1)), 512)
            up = array.array("f", [0.0]) * N
            for k in range(K): up[6 * k] = 6.0 * h_hp[k]
            h_post = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
        A = np.zeros((N, K), dtype=np.float64)
        for k in range(K):
            L_c = N - 6 * k
            A[6 * k:, k] = h_post[:L_c] * (400.0 * w_pre[k])
        return A

    D2 = np.zeros((K - 2, K))
    for k in range(K - 2):
        D2[k, k] = 1.0; D2[k, k + 1] = -2.0; D2[k, k + 2] = 1.0

    for pl in ("post_BP", "pre_BP", "mid_HP_LP", "mid_LP_HP"):
        A = build_A(pl)
        ATA = A.T @ A + 1e-14 * (D2.T @ D2)
        env = np.linalg.solve(ATA, A.T @ m1)
        res = m1 - A @ env
        snr = 10.0 * np.log10(np.sum(m1**2) / np.sum(res**2))
        print(f"Placement {pl:10s}: fit SNR = {snr:7.2f} dB, min(env)={np.min(env):.6f}, max(env)={np.max(env):.6f}")
        if snr > 80.0:
            pks = np.maximum.accumulate(np.maximum(0.001, np.abs(y_8k)))
            for k in range(18, 66):
                print(f"  k={k:3d}: pk={pks[k]:.7f}  env={env[k]:.7f}  d_env={env[k]-env[k-1]:+.7f}")


if __name__ == "__main__":
    main()
