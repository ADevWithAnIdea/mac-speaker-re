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


def sim_alc_env(y_8k, a_att, a_rel, H=4000, variant="att_and_hold"):
    s1 = 0.001
    s2 = 0.001
    hold = 0
    out = []
    for x in y_8k:
        ax = abs(x)
        if variant == "att_and_hold":
            if ax > s1:
                s1 = s1 + a_att * (ax - s1)
                c2 = a_att if hold > 0 else a_rel
                s2 = s2 + c2 * (s1 - s2)
                hold = H
            else:
                if hold > 0:
                    hold -= 1
                else:
                    s1 = s1 + a_rel * (ax - s1)
                s2 = s2 + a_rel * (s1 - s2)
        elif variant == "att_always":
            if ax > s1:
                s1 = s1 + a_att * (ax - s1)
                s2 = s2 + a_att * (s1 - s2)
                hold = H
            else:
                if hold > 0:
                    hold -= 1
                else:
                    s1 = s1 + a_rel * (ax - s1)
                s2 = s2 + a_rel * (s1 - s2)
        elif variant == "att_and_hold_s1_after":
            # What if c2 = a_att when ax > s1 and hold > 0, with s2 updated from s1_new? (same as att_and_hold)
            # What if s1 = s1 + a_att*(ax - s1) ALWAYS when ax > s1, and hold = H,
            # and s2 uses a_att ONLY when (ax > s2 && hold_old > 0)?
            if ax > s1:
                s1 = s1 + a_att * (ax - s1)
                c2 = a_att if (hold > 0) else a_rel
                s2 = s2 + c2 * (s1 - s2)
                hold = H
            else:
                if hold > 0:
                    hold -= 1
                else:
                    s1 = s1 + a_rel * (ax - s1)
                s2 = s2 + a_rel * (s1 - s2)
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

    print("=== Test att_and_hold vs att_always with a_att = 1 - exp(-2.5) ===")
    for name, sig, xm in tests:
        N = len(xm); K = N // 6
        m1 = run_mon3(sig, 1)
        y_lp = run_bqm(lib, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        v_8k = array.array("f", [abs(x) for x in y_8k])
        s_pre = run_t3(lib, hp1 + hp1 + lp1, v_8k, 512)

        for var in ("att_and_hold", "att_always"):
            env = sim_alc_env(y_8k, a_att, a_rel, variant=var)
            s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
            w = run_t3(lib, lp1, s_g, 512)
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            c = oracle.compare_f32(m1, pred)
            print(f"  {name:14s} [{var:12s}]: SNR = {c['snr_db']:7.2f} dB, max_abs = {c['max_abs']:.3e}")

    # Test on 1.0s hold+release curve too!
    N2 = sr; K2 = N2 // 6
    s_pr = array.array("f", [0.0] * (N2 * 2))
    xm_pr = array.array("f", [0.0] * N2)
    s_pr[0] = 0.3; s_pr[1] = 0.3; xm_pr[0] = 0.3
    for i in range(960, N2):
        v = 1e-5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_pr[2 * i] = v; s_pr[2 * i + 1] = v; xm_pr[i] = v
    m1_pr = run_mon3(s_pr, 1)
    y_lp_pr = run_bqm(lib, lp4, xm_pr, 512)
    y_8k_pr = [y_lp_pr[6 * k] for k in range(K2)]
    v_8k_pr = array.array("f", [abs(x) for x in y_8k_pr])
    s_pre_pr = run_t3(lib, hp1 + hp1 + lp1, v_8k_pr, 512)
    env_pr = sim_alc_env(y_8k_pr, a_att, a_rel, variant="att_and_hold")
    s_g_pr = array.array("f", [f32(s_pre_pr[k] * 400.0 * env_pr[k]) for k in range(K2)])
    w_pr = run_t3(lib, lp1, s_g_pr, 512)
    up_pr = array.array("f", [0.0] * N2)
    for k in range(K2): up_pr[6 * k] = f32(6.0 * w_pr[k])
    pred_pr = run_t3(lib, ell7, up_pr, 512)
    c_pr = oracle.compare_f32(m1_pr, pred_pr)
    print(f"\n  1.0s hold+release [att_and_hold]: SNR = {c_pr['snr_db']:7.2f} dB, max_abs = {c_pr['max_abs']:.3e}")
    # Also check specifically the tail (t = 30ms..1000ms where probe is active!)
    c_tail = oracle.compare_f32(m1_pr[1440:], pred_pr[1440:])
    print(f"  1.0s tail (30..1000ms)          : SNR = {c_tail['snr_db']:7.2f} dB, max_abs = {c_tail['max_abs']:.3e}")


if __name__ == "__main__":
    main()
