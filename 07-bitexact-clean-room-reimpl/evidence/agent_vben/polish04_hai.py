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
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # Prepare pole-canceled impulse (p3=4, fc=230) -> flat-spectrum H_AI test!
    lp2 = butt_lp_exact(230.0, 2)[0]
    b0, b1, b2, a1, a2 = lp2
    A = [1.0, 2.0 * a1, a1 * a1 + 2.0 * a2, 2.0 * a1 * a2, a2 * a2]
    scale = 1.0 / (6.0 * b0 * b0)
    N = 1024
    xm = array.array("f", [0.0] * N)
    for i, c in enumerate(A):
        xm[i] = f32(c * scale)
    s_in = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s_in[2 * i] = xm[i]; s_in[2 * i + 1] = xm[i]

    y_obs_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_in, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    y_obs_512 = oracle.deinterleave(oracle.run_box("VirtBass", s_in, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    y_lp_1 = run_t3(lib_bq, [lp2, lp2], xm, 1)
    y_lp_512 = run_t3(lib_bq, [lp2, lp2], xm, 512)
    up_1 = array.array("f", [0.0] * N)
    up_512 = array.array("f", [0.0] * N)
    up1_raw = array.array("f", [0.0] * N)
    up512_raw = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up_1[k] = f32(6.0 * y_lp_1[k])
        up_512[k] = f32(6.0 * y_lp_512[k])
        up1_raw[k] = y_lp_1[k]
        up512_raw[k] = y_lp_512[k]

    # WAIT A SECOND! Check y_obs_1[0] vs y_obs_512[0] and check y_obs_1[0] / up_1[0]!
    print(f"y_obs_1[0]   = {y_obs_1[0]:.10e} ({f32hex(y_obs_1[0])})")
    print(f"y_obs_512[0] = {y_obs_512[0]:.10e} ({f32hex(y_obs_512[0])})")
    print(f"up_1[0]      = {up_1[0]:.10e} ({f32hex(up_1[0])}),  up_512[0] = {up_512[0]:.10e} ({f32hex(up_512[0])})")

    # Build scipy ellip(7, 1.0, 100.0, 1/12) with ALL possible gain distributions & pairings!
    z, p, k_g = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="zpk")
    sos_sc = zpk2sos(z, p, k_g, pairing="nearest")
    # Also try ALL 6 pole-zero pairings!
    # Separate real pole/zero and 3 complex pole pairs / 3 complex zero pairs:
    rp = [v.real for v in p if abs(v.imag) < 1e-9][0]
    rz = [v.real for v in z if abs(v.imag) < 1e-9][0]
    cp = sorted([v for v in p if v.imag > 1e-9], key=lambda v: abs(v))
    cz = sorted([v for v in z if v.imag > 1e-9], key=lambda v: -2.0 * v.real, reverse=True)

    print("\n=== Test ALL 6 pole-zero pairings x ALL 24 section orders x gain schemes on y_obs_1 (bs=1) & y_obs_512 ===")
    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    for scheme_name in ("all_on_s0", "all_on_first", "all_on_last", "unity_DC", "equal_g1/4", "Linf_cum", "6g_on_first", "6g_on_s0", "unsc_post_g", "unsc_pre_g"):
        best1 = (-1e9, None)
        best5 = (-1e9, None)
        for zperm in permutations(range(3)):
            base = [(1.0, 1.0, 0.0, -rp, 0.0)]
            for i in range(3):
                pi = cp[i]; zi = cz[zperm[i]]
                base.append((1.0, -2.0 * zi.real, 1.0, -2.0 * pi.real, abs(pi) ** 2))

            for sperm in permutations(range(4)):
                ordered = [base[i] for i in sperm]
                use_u1 = up_1; use_u5 = up_512
                post_mul = None
                if scheme_name == "all_on_s0":
                    secs = [scale_s(s, k_g if sperm[idx] == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme_name == "all_on_first":
                    secs = [scale_s(s, k_g if idx == 0 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme_name == "all_on_last":
                    secs = [scale_s(s, k_g if idx == 3 else 1.0) for idx, s in enumerate(ordered)]
                elif scheme_name == "unity_DC":
                    secs = [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in ordered]
                elif scheme_name == "equal_g1/4":
                    g4 = k_g ** 0.25
                    secs = [scale_s(s, g4) for s in ordered]
                elif scheme_name == "Linf_cum":
                    # Cumulative L-inf scaling (MATLAB zp2sos 'inf')
                    secs = []
                    g_acc = 1.0
                    sos_cum = []
                    for idx, s in enumerate(ordered):
                        if idx < 3:
                            sos_cum.append([s[0], s[1], s[2], 1.0, s[3], s[4]])
                            _, H = sosfreqz(np.array(sos_cum), worN=2048)
                            pk = float(np.max(np.abs(H)))
                            sc = 1.0 / pk
                            sos_cum[-1][0] *= sc; sos_cum[-1][1] *= sc; sos_cum[-1][2] *= sc
                            secs.append(scale_s(s, sc))
                            g_acc *= sc
                        else:
                            secs.append(scale_s(s, k_g / g_acc))
                elif scheme_name == "6g_on_first":
                    secs = [scale_s(s, 6.0 * k_g if idx == 0 else 1.0) for idx, s in enumerate(ordered)]
                    use_u1 = up1_raw; use_u5 = up512_raw
                elif scheme_name == "6g_on_s0":
                    secs = [scale_s(s, 6.0 * k_g if sperm[idx] == 0 else 1.0) for idx, s in enumerate(ordered)]
                    use_u1 = up1_raw; use_u5 = up512_raw
                elif scheme_name == "unsc_post_g":
                    secs = [scale_s(s, 1.0) for s in ordered]
                    post_mul = f32(k_g)
                elif scheme_name == "unsc_pre_g":
                    secs = [scale_s(s, 1.0) for s in ordered]
                    use_u1 = array.array("f", [f32(v * f32(k_g)) for v in up_1])
                    use_u5 = array.array("f", [f32(v * f32(k_g)) for v in up_512])

                p1 = run_t3(lib_bq, secs, use_u1, 1)
                p5 = run_t3(lib_bq, secs, use_u5, 512)
                if post_mul is not None:
                    p1 = array.array("f", [f32(v * post_mul) for v in p1])
                    p5 = array.array("f", [f32(v * post_mul) for v in p5])
                c1 = oracle.compare_f32(y_obs_1, p1)
                c5 = oracle.compare_f32(y_obs_512, p5)
                if c1["snr_db"] > best1[0]: best1 = (c1["snr_db"], zperm, sperm, c1["max_ulp"], c1["diffs"])
                if c5["snr_db"] > best5[0]: best5 = (c5["snr_db"], zperm, sperm, c5["max_ulp"], c5["diffs"])
        print(f"  {scheme_name:12s}: bs=1 {best1[0]:6.2f}dB (ulp={best1[3]:5d}, zp={best1[1]}, sp={best1[2]}) | bs=512 {best5[0]:6.2f}dB (ulp={best5[3]:5d}, zp={best5[1]}, sp={best5[2]})")


if __name__ == "__main__":
    main()
