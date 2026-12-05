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


def f32(x): return ctypes.c_float(x).value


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
    s60 = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v
        xm[i] = v

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = [y_lp[6 * k] for k in range(K)]
    v_8k = array.array("f", [abs(x) for x in y_8k])

    # Instant peak-hold envelope: env[k] = max(0.001, max_{j<=k} |y_8k[j]|)
    pk = 0.001
    env_inst = []
    for x in y_8k:
        ax = abs(x)
        if ax > pk: pk = ax
        env_inst.append(pk)

    # Test 1: EXACT forward sim with instant peak-hold env_inst!
    # Check: after_HP+LP0, mid_HP0LP0_HP1LP1, post_BP, mid_HP_LP, AND 1-pole smooth on env_inst!
    m1 = run_mon3(s60, 1, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0)
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    def test_split(name, pre, post, env):
        s_pre = run_t3(lib, pre, v_8k, 512) if pre else v_8k
        s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
        w = run_t3(lib, post, s_g, 512) if post else s_g
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        c = oracle.compare_f32(m1, pred)
        print(f"  {name:30s}: SNR = {c['snr_db']:7.2f} dB, max_abs = {c['max_abs']:.3e}")
        return c["snr_db"]

    print("=== Test 1: Instant peak-hold env[k] = max(0.001, |y_8k|) on p5=4, p6=4 ===")
    test_split("HP0+HP1+LP0 -> g -> LP1", hp1+hp1+lp1, lp1, env_inst)
    test_split("HP0+LP0 -> g -> HP1+LP1", hp1+lp1, hp1+lp1, env_inst)
    test_split("HP0+HP1 -> g -> LP0+LP1", hp1+hp1, lp1+lp1, env_inst)
    test_split("HP0+HP1+LP0+LP1 -> g",    hp1+hp1+lp1+lp1, [], env_inst)

    # Test 1b: What if env has a tiny lag (d=0, 1, 2) or 1-pole attack on top of HP0+HP1+LP0 -> g -> LP1?
    print("\n=== Test 1b: HP0+HP1+LP0 -> g -> LP1 with lag / attack a ===")
    for lag in (0, 1, 2):
        env_l = [0.001] * lag + env_inst[:K - lag]
        test_split(f"lag={lag}", hp1+hp1+lp1, lp1, env_l)
    for a in (0.1, 0.2, 0.3, 0.5, 0.7, 0.833333, 0.9, 0.95, 1.0):
        e = 0.001; arr = []
        for x in y_8k:
            ax = abs(x)
            if ax > e: e = e + a * (ax - e)
            arr.append(e)
        test_split(f"attack a={a:.4f}", hp1+hp1+lp1, lp1, arr)

    # Test 2: VARY p5 (LP order = 2, 4, 6, 8) and p6 (HP order = 2, 4, 6, 8)!
    print("\n=== Test 2: Vary p5 (LP order) and p6 (HP order) with instant peak-hold ===")
    for p5, p6 in ((2, 4), (4, 4), (6, 4), (8, 4), (4, 2), (4, 6), (4, 8), (6, 6)):
        m1_v = run_mon3(s60, 1, nld=1.0, fc=230.0, p3=4.0, p5=float(p5), p6=float(p6))
        oh5 = (p5 + 1) // 2
        oh6 = (p6 + 1) // 2
        hp_half = butt_sos_bg(230.0, oh6, True, 8000.0)
        lp_half = butt_sos_bg(374.98126220703125, oh5, False, 8000.0)
        # Note: odd oh5/oh6 adds z^-1 delay and polarity (-1)^oh6? Wait check m0 polarity!
        m0_v = run_mon3(s60, 0, nld=1.0, fc=230.0, p3=4.0, p5=float(p5), p6=float(p6))

        def eval_case(pre, post, env):
            s_pre = run_t3(lib, pre, v_8k, 512) if pre else v_8k
            s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
            w = run_t3(lib, post, s_g, 512) if post else s_g
            # Check delay if odd oh5 or oh6
            d = (1 if oh5 % 2 == 1 else 0) + (1 if oh6 % 2 == 1 else 0)
            if d > 0:
                w = array.array("f", [0.0] * d + list(w[:-d]))
            pol = -1.0 if oh6 % 2 == 1 else 1.0
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = f32(6.0 * pol * w[k])
            pred = run_t3(lib, ell7, up, 512)
            return oracle.compare_f32(m1_v, pred)["snr_db"]

        # Compare: (A) all HP + first LP_half -> g -> second LP_half
        #          (B) all BP -> g -> nothing
        #          (C) all HP -> g -> all LP
        #          (D) all BP -> g -> fixed Butt2_LP(375)? No, m0 doesn't have extra LP!
        #          (E) all HP + LP[:-1] -> g -> LP[-1] (just last biquad!)
        snr_A = eval_case(hp_half*2 + lp_half, lp_half, env_inst)
        snr_B = eval_case(hp_half*2 + lp_half*2, [], env_inst)
        snr_C = eval_case(hp_half*2, lp_half*2, env_inst)
        all_lp = lp_half * 2
        snr_E = eval_case(hp_half*2 + all_lp[:-1], all_lp[-1:], env_inst)
        print(f"  p5={p5}, p6={p6} (oh5={oh5},oh6={oh6}): A(after LP_half)={snr_A:6.2f}dB | B(post_BP)={snr_B:6.2f}dB | C(mid_HP_LP)={snr_C:6.2f}dB | E(before last LP bq)={snr_E:6.2f}dB")


if __name__ == "__main__":
    main()
