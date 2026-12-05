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


def sim_env(y_8k, a_att, a_rel, H=4000, mode="prev_hold"):
    s1 = 0.001
    s2 = 0.001
    hold = 0
    out = []
    for x in y_8k:
        ax = abs(x)
        was_holding = (hold > 0)
        if ax > s1:
            s1 = s1 + a_att * (ax - s1)
            hold = H
        elif hold > 0:
            hold -= 1
        else:
            s1 = s1 + a_rel * (ax - s1)

        if mode == "prev_hold":
            # Use a_att if was_holding, else a_rel!
            c2 = a_att if was_holding else a_rel
            s2 = s2 + c2 * (s1 - s2)
        elif mode == "always_att_if_gt":
            c2 = a_att if s1 > s2 else a_rel
            s2 = s2 + c2 * (s1 - s2)
        elif mode == "s2_before_s1":
            # Wait: if s2 uses s1_old, s2[0] wouldn't move; if s2 uses prev_gt:
            pass
        elif mode == "prev_hold_or_gt":
            c2 = a_att if (was_holding and s1 >= s2) else a_rel
            s2 = s2 + c2 * (s1 - s2)
        out.append(s2)
    return out


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    a_att = 1.0 - math.exp(-2.5)          # 0.9179150013761012
    a_rel = 1.0 - math.exp(-1.0 / 4000.0) # 0.0002499687526040...

    print(f"a_att = 1 - exp(-2.5) = {a_att:.10f}")
    print(f"a_rel = 1 - exp(-1/4000) = {a_rel:.10f}")
    print(f"a_att * a_rel = {a_att * a_rel:.10f}  (measured at k=0: 0.00022946)")

    # Test on 4 signals:
    # 1) Small impulse amp=0.3
    # 2) Double impulse (0.3 at k=0, 0.6 at k=30)
    # 3) 60 Hz amp=0.004
    # 4) 150 Hz amp=0.004
    tests = []

    N1 = 600
    im1 = array.array("f", [0.0] * (N1 * 2)); im1[0] = 0.3; im1[1] = 0.3
    xm1 = array.array("f", [0.3] + [0.0] * (N1 - 1))
    tests.append(("small_imp_0.3", im1, xm1))

    im2 = array.array("f", [0.0] * (N1 * 2)); im2[0] = 0.3; im2[1] = 0.3; im2[360] = 0.6; im2[361] = 0.6
    xm2 = array.array("f", [0.0] * N1); xm2[0] = 0.3; xm2[180] = 0.6
    tests.append(("double_imp", im2, xm2))

    N3 = 1800
    for freq in (60.0, 150.0):
        s = array.array("f", [0.0] * (N3 * 2))
        xm = array.array("f", [0.0] * N3)
        for i in range(N3):
            v = 0.004 * math.sin(2.0 * math.pi * freq * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
        tests.append((f"sin_{int(freq)}Hz", s, xm))

    print("\n=== Test 2-stage (a_att = 1-exp(-2.5), a_rel = 1-exp(-1/4000)) across 4 test signals ===")
    for name, sig, xm in tests:
        N = len(xm); K = N // 6
        m1 = run_mon3(sig, 1)
        y_lp = run_bqm(lib, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        v_8k = array.array("f", [abs(x) for x in y_8k])
        s_pre = run_t3(lib, hp1 + hp1 + lp1, v_8k, 512)

        def eval_e(env):
            s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
            w = run_t3(lib, lp1, s_g, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            return oracle.compare_f32(m1, pred)["snr_db"]

        snr_ph = eval_e(sim_env(y_8k, a_att, a_rel, mode="prev_hold"))
        snr_gt = eval_e(sim_env(y_8k, a_att, a_rel, mode="always_att_if_gt"))
        print(f"  {name:15s}: prev_hold = {snr_ph:7.2f} dB  |  always_att_if_gt = {snr_gt:7.2f} dB")

    # ALSO TEST: Sweep exact a_att around 0.917915 on small_imp_0.3 and sin_60Hz!
    print("\n=== Fine sweep of a_att around 0.917915 (prev_hold mode) ===")
    for name, sig, xm in (tests[0], tests[1], tests[2]):
        N = len(xm); K = N // 6
        m1 = run_mon3(sig, 1)
        y_lp = run_bqm(lib, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        v_8k = array.array("f", [abs(x) for x in y_8k])
        s_pre = run_t3(lib, hp1 + hp1 + lp1, v_8k, 512)
        best = (-1e9, 0)
        for ai in range(9000, 9350, 5):
            aa = ai / 10000.0
            env = sim_env(y_8k, aa, a_rel, mode="prev_hold")
            s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
            w = run_t3(lib, lp1, s_g, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            snr = oracle.compare_f32(m1, pred)["snr_db"]
            if snr > best[0]: best = (snr, aa)
        print(f"  {name:15s}: best SNR = {best[0]:7.2f} dB at a_att = {best[1]:.5f}")

    # ALSO TEST: Check exact knee of g_in(0) at k=0 for amp = 1.0e6 .. 1.5e6!
    print("\n=== Fine sweep of g_in(0) knee around y0 = 0.05..0.065 (NLD=1) ===")
    for y0_t in (0.048, 0.050, 0.052, 0.054, 0.05447, 0.055, 0.056, 0.058, 0.060, 0.062, 0.065):
        amp = y0_t / 4.92299748e-8
        im = array.array("f", [0.0] * 64); im[0] = amp; im[1] = amp
        m0 = run_mon3(im, 0); m1 = run_mon3(im, 1)
        gt = m1[0] / m0[0]
        # Expected env0 = 0.001 + 0.00022946 * (y0_t - 0.001)
        env0 = 0.001 + 0.00022946 * (y0_t - 0.001)
        gin = gt / (env0 / 0.05)
        pk_in = 1.0 / gin
        print(f"  y0={y0_t:.5f}: g_tot={gt:.7f}  g_in={gin:.7f}  1/g_in={pk_in:.7f}  (1/g_in)/y0={pk_in/y0_t:.7f}")


if __name__ == "__main__":
    main()
