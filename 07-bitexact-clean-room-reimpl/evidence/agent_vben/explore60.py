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
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    # 1. Re-check k=0 impulse with NLD=1 for amp = 2e4 .. 2e6!
    print("=== 1. Exact k=0 impulse (NLD=1) ===")
    for amp in (2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6):
        im = array.array("f", [0.0] * 64)
        im[0] = amp; im[1] = amp
        m0 = run_mon3(im, 0)
        m1 = run_mon3(im, 1)
        y0 = 4.92299748e-8 * amp
        gtot = m1[0] / m0[0]
        env0 = gtot / 400.0
        a_eff = (env0 - 0.001) / (y0 - 0.001) if y0 > 0.001 else 0.0
        print(f"  amp={amp:7.1e} y0={y0:.6f}: g_tot(0)={gtot:.8f}  env0={env0:.8f}  (env0-0.001)/(y0-0.001)={a_eff:.8f}")

    # 2. Fine sweep of attack coefficient `a` on 60 Hz amp=0.004 (AND 150 Hz amp=0.004!)
    N = 1800; K = N // 6
    for freq in (60.0, 150.0):
        s = array.array("f", [0.0] * (N * 2))
        xm = array.array("f", [0.0] * N)
        for i in range(N):
            v = 0.004 * math.sin(2.0 * math.pi * freq * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
        m1 = run_mon3(s, 1)
        y_lp = run_bqm(lib, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        v_8k = array.array("f", [abs(x) for x in y_8k])
        s_pre = run_t3(lib, hp1 + hp1 + lp1, v_8k, 512)

        def eval_env(env):
            s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
            w = run_t3(lib, lp1, s_g, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            return oracle.compare_f32(m1, pred)["snr_db"]

        print(f"\n=== 2. Fine attack sweep on {freq:.0f} Hz amp=0.004 (HP0+HP1+LP0 -> g -> LP1) ===")
        # Model A: single 1-pole attack: if |y| > e: e += a*(|y|-e)
        bestA = (-1e9, 0)
        for ai in range(750, 900, 2):
            a = ai / 1000.0
            e = 0.001; arr = []
            for x in y_8k:
                ax = abs(x)
                if ax > e: e = e + a * (ax - e)
                arr.append(e)
            snr = eval_env(arr)
            if snr > bestA[0]: bestA = (snr, a)
        print(f"  Model A (1-pole attack): best SNR = {bestA[0]:.2f} dB at a = {bestA[1]:.4f}")

        # Model B: 2-stage! Stage 1: instant peak hold (or attack a1), Stage 2: 1-pole attack a2!
        bestB = (-1e9, None)
        for a1 in (0.5, 0.7, 0.8, 0.8333333, 0.9, 0.95, 1.0):
            for a2 in (0.5, 0.7, 0.8, 0.8333333, 0.85, 0.9, 0.95, 0.98, 1.0):
                s1 = 0.001; s2 = 0.001; arr = []
                for x in y_8k:
                    ax = abs(x)
                    if ax > s1: s1 = s1 + a1 * (ax - s1)
                    if s1 > s2: s2 = s2 + a2 * (s1 - s2)
                    arr.append(s2)
                snr = eval_env(arr)
                if snr > bestB[0]: bestB = (snr, (a1, a2))
        print(f"  Model B (2-stage attack): best SNR = {bestB[0]:.2f} dB at (a1,a2) = {bestB[1]}")

        # Model C: Stage 1 attacks with a1, Stage 2 ALWAYS smooths s1 with a2 (even when s1==s2? same during rise!)
        # Wait: what if Stage 1 is instant peak hold, and Stage 2 is 2-pole / biquad?
        # Let's check exact 1-pole on 0.8333333 vs 0.81..0.85!
        for a in (0.80, 0.81, 0.82, 0.825, 0.83, 0.8333333, 0.835, 0.84, 0.85):
            e = 0.001; arr = []
            for x in y_8k:
                ax = abs(x)
                if ax > e: e = e + a * (ax - e)
                arr.append(e)
            print(f"    a={a:.7f}: SNR = {eval_env(arr):.2f} dB")

    # 3. ALSO CHECK: On p5=6, p6=6 (STOCK ORDERS!), verify odd-order z^-1 placement!
    print("\n=== 3. Check stock orders p5=6, p6=6 (oh5=3, oh6=3) with a=0.8333333 ===")
    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
    m1_st = run_mon3(s, 1, p5=6.0, p6=6.0)
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = [y_lp[6 * k] for k in range(K)]
    v_8k = array.array("f", [abs(x) for x in y_8k])
    hp3 = butt_sos_bg(230.0, 3, True, 8000.0)
    lp3 = butt_sos_bg(374.98126220703125, 3, False, 8000.0)
    # Build env with a = 0.8333333
    e = 0.001; env83 = []
    for x in y_8k:
        ax = abs(x)
        if ax > e: e = e + 0.8333333 * (ax - e)
        env83.append(e)
    for d_pre, d_post in ((0, 0), (1, 1), (2, 0), (0, 2), (1, 0), (0, 1)):
        s_pre = run_t3(lib, hp3 + hp3 + lp3, v_8k, 512)
        if d_pre: s_pre = array.array("f", [0.0] * d_pre + list(s_pre[:-d_pre]))
        s_g = array.array("f", [f32(-s_pre[k] * 400.0 * env83[k]) for k in range(K)])
        w = run_t3(lib, lp3, s_g, 512)
        if d_post: w = array.array("f", [0.0] * d_post + list(w[:-d_post]))
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        print(f"  p5=6,p6=6 (d_pre={d_pre}, d_post={d_post}): SNR = {oracle.compare_f32(m1_st, pred)['snr_db']:.2f} dB")


if __name__ == "__main__":
    main()
