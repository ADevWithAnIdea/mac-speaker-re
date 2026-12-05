import array
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt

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


def main():
    # Use WHITE NOISE (N = 2048, p3=4, fc=230) so EVERY sample excites H_AI!
    rng = np.random.default_rng(777)
    N = 2048
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_4 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_512 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl4 = run_t3(lib_bq, lp4, xm, 4)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

    z, p, k_g = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="zpk")
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")

    # Subtract EXACT f64 response of (up5 - up1) and (up4 - up1) to isolate PURE H_AI quantization delta!!
    f64_1 = sosfilt(sos_sc, np.array(up1, dtype=np.float64))
    f64_4 = sosfilt(sos_sc, np.array(up4, dtype=np.float64))
    f64_5 = sosfilt(sos_sc, np.array(up5, dtype=np.float64))

    do_51 = (m2_512 - m2_1) - (f64_5 - f64_1)
    do_41 = (m2_4 - m2_1) - (f64_4 - f64_1)
    print(f"PURE H_AI bs-delta norms: ||do_51|| = {np.linalg.norm(do_51):.4e}, ||do_41|| = {np.linalg.norm(do_41):.4e}")
    print(f"  vs total (m2_512-m2_1) norm = {np.linalg.norm(m2_512 - m2_1):.4e}")

    # Now search ALL 6 pole-zero pairings x 24 perms x gain schemes for PURE H_AI delta fingerprint!!
    rp = [v.real for v in p if abs(v.imag) < 1e-9][0]
    cp = sorted([v for v in p if v.imag > 1e-9], key=lambda v: abs(v))
    cz = sorted([v for v in z if v.imag > 1e-9], key=lambda v: -2.0 * v.real, reverse=True)

    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    print("\n=== PURE H_AI FINGERPRINT SEARCH (do_51 AND do_41 correlation!) ===")
    for scheme in ("all_on_s0", "all_on_first", "all_on_last", "unity_DC", "equal_g1/4", "unsc_post_g", "unsc_pre_g"):
        best = (-2.0, None)
        for zperm in permutations(range(3)):
            base = [(1.0, 1.0, 0.0, -rp, 0.0)]
            for i in range(3):
                pi = cp[i]; zi = cz[zperm[i]]
                base.append((1.0, -2.0 * zi.real, 1.0, -2.0 * pi.real, abs(pi) ** 2))
            for sperm in permutations(range(4)):
                ordered = [base[i] for i in sperm]
                u1_in, u4_in, u5_in = up1, up4, up5
                post_m = None
                if scheme == "all_on_s0":
                    secs = [scale_s(s, k_g if sperm[idx] == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme == "all_on_first":
                    secs = [scale_s(s, k_g if idx == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme == "all_on_last":
                    secs = [scale_s(s, k_g if idx == 3 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme == "unity_DC":
                    secs = [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in ordered]
                elif scheme == "equal_g1/4":
                    secs = [scale_s(s, k_g ** 0.25) for s in ordered]
                elif scheme == "unsc_post_g":
                    secs = [scale_s(s, 1.0) for s in ordered]; post_m = f32(k_g)
                elif scheme == "unsc_pre_g":
                    secs = [scale_s(s, 1.0) for s in ordered]
                    u1_in = array.array("f", [f32(v * f32(k_g)) for v in up1])
                    u4_in = array.array("f", [f32(v * f32(k_g)) for v in up4])
                    u5_in = array.array("f", [f32(v * f32(k_g)) for v in up5])

                q1 = np.array(run_t3(lib_bq, secs, u1_in, 1), dtype=np.float64)
                q4 = np.array(run_t3(lib_bq, secs, u4_in, 4), dtype=np.float64)
                q5 = np.array(run_t3(lib_bq, secs, u5_in, 512), dtype=np.float64)
                if post_m is not None:
                    q1 = np.array([f32(v * post_m) for v in q1], dtype=np.float64)
                    q4 = np.array([f32(v * post_m) for v in q4], dtype=np.float64)
                    q5 = np.array([f32(v * post_m) for v in q5], dtype=np.float64)
                dq51 = (q5 - q1) - (f64_5 - f64_1)
                dq41 = (q4 - q1) - (f64_4 - f64_1)
                c51 = np.dot(do_51, dq51) / (np.linalg.norm(do_51) * max(np.linalg.norm(dq51), 1e-30))
                c41 = np.dot(do_41, dq41) / (np.linalg.norm(do_41) * max(np.linalg.norm(dq41), 1e-30))
                score = 0.5 * (c51 + c41)
                if score > best[0]:
                    snr1 = 10 * np.log10(np.sum(m2_1**2) / np.sum((m2_1 - q1)**2))
                    best = (score, c51, c41, zperm, sperm, np.linalg.norm(dq51) / np.linalg.norm(do_51), snr1)
        print(f"  {scheme:12s}: c51={best[1]:+.5f} c41={best[2]:+.5f} norm_rat={best[5]:.3f} snr1={best[6]:6.2f}dB zp={best[3]} sp={best[4]}")


if __name__ == "__main__":
    main()
