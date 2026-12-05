import array
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip, zpk2sos, sosfreqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def f32hex(x): return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # 1. Measure EXACT h_AI[0..5] on an impulse x[0] = 1.0 (bs=1, p3=4, fc=230)!
    N = 1024
    im = array.array("f", [0.0] * (N * 2)); im[0] = 1.0; im[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_t3(lib_bq, lp4, array.array("f", [1.0] + [0.0]*(N-1)), 1)
    u0 = f32(6.0 * y_lp[0])
    print("=== 1. Exact measured h_AI[0..5] vs scipy ellip(7, 1, 100, 2000/24000) ===")
    sos_sc = ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output="sos")
    # Compute double-precision impulse response of sos_sc
    from scipy.signal import sosfilt
    h_sc = sosfilt(sos_sc, np.array([1.0] + [0.0]*15))
    for n in range(6):
        hm = m2_imp[n] / u0
        print(f"  h_AI[{n}]: meas={hm:+.10e}  scipy={h_sc[n]:+.10e}  rel={(hm-h_sc[n])/h_sc[n]:+.3e}")

    # Wait: check ratio h_AI[n]/h_AI[0] (INDEPENDENT of gain g_tot!)!
    print("\n  Normalized h_AI[n]/h_AI[0] (gain-independent!):")
    for n in range(1, 6):
        rm = m2_imp[n] / m2_imp[0]
        rs = h_sc[n] / h_sc[0]
        print(f"  h[{n}]/h[0]: meas={rm:+.10f}  scipy={rs:+.10f}  diff={rm-rs:+.3e}")

    # 2. Check ALL standard SOS gain distributions of ellip(7, 1.0, 100.0, 2000/24000) on WHITE NOISE (bs=1 and bs=512)!
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N * 2))
    xm_wn = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm_wn[i] = v
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_512 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    yl_1 = run_t3(lib_bq, lp4, xm_wn, 1)
    yl_512 = run_t3(lib_bq, lp4, xm_wn, 512)
    up_1 = array.array("f", [0.0] * N)
    up_512 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up_1[k] = f32(6.0 * yl_1[k])
        up_512[k] = f32(6.0 * yl_512[k])

    # Extract unscaled sections (b0 = 1) + overall gain g_tot
    g_tot = float(sos_sc[0][0])
    base = [
        (1.0, 1.0, 0.0, float(sos_sc[0][4]), 0.0),
        (1.0, float(sos_sc[1][1]), 1.0, float(sos_sc[1][4]), float(sos_sc[1][5])),
        (1.0, float(sos_sc[2][1]), 1.0, float(sos_sc[2][4]), float(sos_sc[2][5])),
        (1.0, float(sos_sc[3][1]), 1.0, float(sos_sc[3][4]), float(sos_sc[3][5])),
    ]

    def scale_sec(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    schemes = {}
    # Scheme 1: All gain on s0 (scipy default)
    schemes["all_on_s0"] = [scale_sec(base[0], g_tot)] + [scale_sec(base[i], 1.0) for i in (1, 2, 3)]
    # Scheme 2: All gain on s1, s2, s3
    schemes["all_on_s3"] = [scale_sec(base[i], 1.0) for i in (0, 1, 2)] + [scale_sec(base[3], g_tot)]
    # Scheme 3: Equal 4th-root gain
    g4 = g_tot ** 0.25
    schemes["equal_g1/4"] = [scale_sec(base[i], g4) for i in range(4)]
    # Scheme 4: Unity DC per section
    udc = []
    for s in base:
        sc = (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])
        udc.append(scale_sec(s, sc))
    schemes["unity_DC"] = udc
    # Scheme 5: Unity peak (L-inf) per section (MATLAB 'inf')
    uinf = []
    g_rem = g_tot
    for i, s in enumerate(base):
        w, H = sosfreqz(np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]]]), worN=8192)
        pk = float(np.max(np.abs(H)))
        if i < 3:
            sc = 1.0 / pk
            uinf.append(scale_sec(s, sc))
            g_rem /= sc
        else:
            uinf.append(scale_sec(s, g_rem))
    schemes["Linf_per_sec"] = uinf
    # Scheme 6: 6*g_tot baked into s0 (so zero-stuff with 1.0 instead of 6.0!)
    schemes["6g_on_s0"] = [scale_sec(base[0], 6.0 * g_tot)] + [scale_sec(base[i], 1.0) for i in (1, 2, 3)]
    # Scheme 7: Unscaled sections (b0=1), multiply by g_tot AFTER (or BEFORE)
    print("\n=== 2. Test gain distribution schemes x 24 perms on white noise (bs=1 & bs=512) ===")
    for name, secs in schemes.items():
        use_up1 = array.array("f", [f32(v/6.0) if name == "6g_on_s0" else v for v in up_1])
        use_up512 = array.array("f", [f32(v/6.0) if name == "6g_on_s0" else v for v in up_512])
        b1 = (-1e9, None); b5 = (-1e9, None)
        for perm in permutations(range(4)):
            cand = [secs[i] for i in perm]
            c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, cand, use_up1, 1))
            c5 = oracle.compare_f32(m2_512, run_t3(lib_bq, cand, use_up512, 512))
            if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], perm, c1["max_ulp"])
            if c5["snr_db"] > b5[0]: b5 = (c5["snr_db"], perm, c5["max_ulp"])
        print(f"  {name:14s}: bs=1  {b1[0]:6.2f}dB (ulp={b1[2]:5d}, perm={b1[1]}) | bs=512 {b5[0]:6.2f}dB (ulp={b5[2]:5d}, perm={b5[1]})")

    # Also test: what if H_AI is computed with `ellip(7, 1.0, 100.0, 2000/24000)` using *6* on input vs *6* on output?
    # Wait: test `all_on_s0` with `s0` FIRST vs LAST!
    print("\n=== 3. Check ALL 4 positions of gain in unscaled sections (bs=1) ===")
    for perm in [(0,1,2,3), (3,2,1,0), (1,2,3,0), (3,1,2,0), (0,3,2,1), (0,1,3,2)]:
        cand_unsc = [scale_sec(base[i], 1.0) for i in perm]
        # Gain BEFORE:
        u_pre = array.array("f", [f32(v * g_tot) for v in up_1])
        p_pre = run_t3(lib_bq, cand_unsc, u_pre, 1)
        # Gain AFTER:
        p_raw = run_t3(lib_bq, cand_unsc, up_1, 1)
        p_post = array.array("f", [f32(v * g_tot) for v in p_raw])
        print(f"  perm={perm}: g_pre={oracle.compare_f32(m2_1, p_pre)['snr_db']:6.2f}dB | g_post={oracle.compare_f32(m2_1, p_post)['snr_db']:6.2f}dB")


if __name__ == "__main__":
    main()
