import array
import ctypes
import math
import struct
import sys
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


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def main():
    N = 1024
    im_c = array.array("f", [0.0] * (N * 2)); im_c[0] = 1.0; im_c[1] = 1.0
    xm_c = array.array("f", [1.0] + [0.0] * (N - 1))
    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_512 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm_c, 1)
    yl5 = run_t3(lib_bq, lp4, xm_c, 512)
    up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    sl = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    p1 = np.array(run_t3(lib_bq, [sl[3], sl[1], sl[2], sl[0]], up1, 1), dtype=np.float64)
    p5 = np.array(run_t3(lib_bq, [sl[3], sl[1], sl[2], sl[0]], up5, 512), dtype=np.float64)

    # 1. Compare oracle(bs=1) vs oracle(bs=512) AND our(bs=1) vs our(bs=512)!!
    print("=== 1. Compare block-size delta: (oracle_512 - oracle_1) vs (our_512 - our_1) ===")
    do = m2_512 - m2_1
    dp = p5 - p1
    print(f"  ||oracle_512 - oracle_1|| = {np.linalg.norm(do):.4e} (max={np.max(np.abs(do)):.4e})")
    print(f"  ||our_512    - our_1   || = {np.linalg.norm(dp):.4e} (max={np.max(np.abs(dp)):.4e})")
    corr_d = np.dot(do, dp) / (np.linalg.norm(do) * np.linalg.norm(dp))
    print(f"  corr(do, dp) = {corr_d:+.6f}")

    # 2. Check correlation of (do, dp) across ALL 24 permutations and ALL 4 gain schemes!!
    #    GENIUS IDEA: The block-size quantization delta `oracle_512 - oracle_1` is a UNIQUE FINGERPRINT
    #    of the EXACT section ordering and gain scaling of H_AI!!
    print("\n=== 2. FINGERPRINT MATCH: corr(oracle_512 - oracle_1, pred_512 - pred_1) across perms & gain schemes! ===")
    from itertools import permutations
    k_g = float(sos_sc[0, 0])
    base = [
        (1.0, 1.0, 0.0, float(sos_sc[0, 4]), 0.0),
        (1.0, float(sos_sc[1, 1]), 1.0, float(sos_sc[1, 4]), float(sos_sc[1, 5])),
        (1.0, float(sos_sc[2, 1]), 1.0, float(sos_sc[2, 4]), float(sos_sc[2, 5])),
        (1.0, float(sos_sc[3, 1]), 1.0, float(sos_sc[3, 4]), float(sos_sc[3, 5])),
    ]
    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    for scheme in ("all_on_s0", "all_on_first", "all_on_last", "unity_DC", "equal_g1/4"):
        best_c = (-2.0, None)
        for perm in permutations(range(4)):
            ordered = [base[i] for i in perm]
            if scheme == "all_on_s0":
                secs = [scale_s(s, k_g if perm[idx] == 0 else 1.0) for idx, s in enumerate(ordered)]
            elif scheme == "all_on_first":
                secs = [scale_s(s, k_g if idx == 0 else 1.0) for idx, s in enumerate(ordered)]
            elif scheme == "all_on_last":
                secs = [scale_s(s, k_g if idx == 3 else 1.0) for idx, s in enumerate(ordered)]
            elif scheme == "unity_DC":
                secs = [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in ordered]
            elif scheme == "equal_g1/4":
                secs = [scale_s(s, k_g ** 0.25) for s in ordered]
            q1 = np.array(run_t3(lib_bq, secs, up1, 1), dtype=np.float64)
            q5 = np.array(run_t3(lib_bq, secs, up5, 512), dtype=np.float64)
            dq = q5 - q1
            cc = np.dot(do, dq) / (np.linalg.norm(do) * max(np.linalg.norm(dq), 1e-30))
            if cc > best_c[0]:
                best_c = (cc, perm, np.linalg.norm(dq) / np.linalg.norm(do))
        print(f"  {scheme:12s}: max corr(do, dq) = {best_c[0]:+.6f}  norm_ratio={best_c[2]:.4f}  perm={best_c[1]}")

    # 3. ALSO CHECK: Compare (m2_512 - m2_1) on WHITE NOISE (N=2048) — even sharper fingerprint!!
    #    AND check WHERE (m2_1 - p1) is largest!
    err1 = m2_1 - p1
    print(f"\n=== 3. Residual (m2_1 - p1) profile (SNR={10*np.log10(np.sum(m2_1**2)/np.sum(err1**2)):.2f} dB) ===")
    # Check against FLOAT64 sosfilt too!
    p_f64 = sosfilt(sos_sc, np.array(up1, dtype=np.float64))
    print(f"  m2_1   vs f64 sosfilt: SNR = {10*np.log10(np.sum(m2_1**2)/np.sum((m2_1-p_f64)**2)):.2f} dB, max_abs = {np.max(np.abs(m2_1-p_f64)):.3e}")
    print(f"  m2_512 vs f64 sosfilt: SNR = {10*np.log10(np.sum(m2_512**2)/np.sum((m2_512-p_f64)**2)):.2f} dB, max_abs = {np.max(np.abs(m2_512-p_f64)):.3e}")
    print(f"  p1(t3) vs f64 sosfilt: SNR = {10*np.log10(np.sum(p1**2)/np.sum((p1-p_f64)**2)):.2f} dB, max_abs = {np.max(np.abs(p1-p_f64)):.3e}")
    print(f"  p5(t3) vs f64 sosfilt: SNR = {10*np.log10(np.sum(p5**2)/np.sum((p5-p_f64)**2)):.2f} dB, max_abs = {np.max(np.abs(p5-p_f64)):.3e}")

    # WAIT A SECOND! Check FFT of (m2_1 - p_f64) and (m2_1 - p1)!
    E1 = np.abs(np.fft.rfft(m2_1 - p_f64))
    M1 = np.abs(np.fft.rfft(m2_1))
    fr = np.fft.rfftfreq(N, 1.0 / 48000.0)
    print("\n  Spectrum of (m2_1 - f64_scipy) at low & passband freqs:")
    for idx in range(0, 50, 5):
        print(f"    f={fr[idx]:6.1f} Hz: |M|={M1[idx]:.4e}  |E|={E1[idx]:.4e}  rel={E1[idx]/max(M1[idx],1e-30):.3e}")


if __name__ == "__main__":
    main()
