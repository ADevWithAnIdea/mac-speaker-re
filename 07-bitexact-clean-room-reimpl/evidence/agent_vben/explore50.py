import array
import ctypes
import math
import sys
from pathlib import Path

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


def f32(x): return ctypes.c_float(x).value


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

    m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = [y_lp[i] for i in range(0, N, 6)]
    hp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2
    lp_8k = butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    bp_8k = hp_8k + lp_8k

    def sim_placement(pl, env_arr):
        v = array.array("f", [abs(x) for x in y_8k])
        if pl == "pre_BP":
            vg = array.array("f", [f32(v[k] * 400.0 * env_arr[k]) for k in range(K)])
            w = run_t3(lib, bp_8k, vg, 512)
        elif pl == "mid_HP_LP":
            wh = run_t3(lib, hp_8k, v, 512)
            wg = array.array("f", [f32(wh[k] * 400.0 * env_arr[k]) for k in range(K)])
            w = run_t3(lib, lp_8k, wg, 512)
        elif pl == "mid_LP_HP":
            wl = run_t3(lib, lp_8k, v, 512)
            wg = array.array("f", [f32(wl[k] * 400.0 * env_arr[k]) for k in range(K)])
            w = run_t3(lib, hp_8k, wg, 512)
        elif pl == "post_BP":
            wb = run_t3(lib, bp_8k, v, 512)
            w = array.array("f", [f32(wb[k] * 400.0 * env_arr[k]) for k in range(K)])
        up = array.array("f", [0.0]) * N
        for k in range(K):
            up[6 * k] = f32(6.0 * w[k])
        return run_t3(lib, ell7, up, 512)

    print("=== Forward sim across ALL 4 placements (instant peak + 1-pole a, and 2-pole a) ===")
    for pl in ("pre_BP", "mid_HP_LP", "mid_LP_HP", "post_BP"):
        best1 = (-1e9, None)
        for a in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.833333, 1.0):
            pk = 0.001; env = 0.001; arr = []
            for x in y_8k:
                ax = abs(x)
                if ax > pk: pk = ax
                env = env + a * (pk - env)
                arr.append(env)
            c = oracle.compare_f32(m1, sim_placement(pl, arr))
            if c["snr_db"] > best1[0]: best1 = (c["snr_db"], a)

        best2 = (-1e9, None)
        for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.833333, 1.0):
            pk = 0.001; s1 = 0.001; s2 = 0.001; arr = []
            for x in y_8k:
                ax = abs(x)
                if ax > pk: pk = ax
                s1 = s1 + a * (pk - s1)
                s2 = s2 + a * (s1 - s2)
                arr.append(s2)
            c = oracle.compare_f32(m1, sim_placement(pl, arr))
            if c["snr_db"] > best2[0]: best2 = (c["snr_db"], a)

        # Also test 2-stage where s1 attacks with a1, s2 smooths with a2!
        best3 = (-1e9, None)
        for a1 in (0.05, 0.1, 0.2, 0.5, 0.833333, 1.0):
            for a2 in (0.00025, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
                s1 = 0.001; s2 = 0.001; arr = []
                for x in y_8k:
                    ax = abs(x)
                    if ax > s1: s1 = s1 + a1 * (ax - s1)
                    s2 = s2 + a2 * (s1 - s2)
                    arr.append(s2)
                c = oracle.compare_f32(m1, sim_placement(pl, arr))
                if c["snr_db"] > best3[0]: best3 = (c["snr_db"], (a1, a2))

        print(f"  {pl:10s}: 1-pole best={best1[0]:6.2f}dB (a={best1[1]}) | 2-pole best={best2[0]:6.2f}dB (a={best2[1]}) | 2-stage best={best3[0]:6.2f}dB {best3[1]}")

    # ALSO TEST: What if g_out is applied AT 48 kHz AFTER ell7?!
    print("\n=== Test: What if g_out is applied AT 48 kHz AFTER ell7? ===")
    # No, remember on impulse at k=0 (explore45), m1[0..5]/m1[0] had ell7 shape — wait let's check m1[0..5]/m1[0] on amp=5e4!
    im = array.array("f", [0.0] * (64 * 2))
    im[0] = 5e4; im[1] = 5e4
    m0_i = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    m1_i = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    print("  m1_i[0..5] / m0_i[0..5] =", [round(m1_i[i] / m0_i[i], 8) for i in range(6)])


if __name__ == "__main__":
    main()
