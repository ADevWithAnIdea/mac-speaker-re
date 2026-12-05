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

    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    # 1. Test clip(g_in * x, -1.2, +1.2) on ALL amplitudes for NLD=1 AND NLD=3!!
    print("=== 1. Test clip(g_in * x, -1.2, +1.2) with g_in = 1 / max(env_in, 0.05) ===")
    N3 = 4800; K3 = N3 // 6
    for nld in (1.0, 3.0):
        for amp in (0.004, 0.05, 0.1, 0.2, 0.5, 1.0):
            s = array.array("f", [0.0] * (N3 * 2))
            xm = array.array("f", [0.0] * N3)
            for i in range(N3):
                v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
                s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
            m1 = run_mon3(s, 1, nld=nld)
            y_lp = run_bqm(lib, lp4, xm, 512)
            y_8k = [y_lp[6 * k] for k in range(K3)]

            for clip_val in (None, 1.2):
                for env_out_init in (0.05, 0.001):
                    s1_in = 0.001; s2_in = 0.001; h_in = 0
                    u_8k = array.array("f", [0.0] * K3)
                    env_in_arr = [0.0] * K3
                    for k in range(K3):
                        x = y_8k[k]
                        ax = abs(x)
                        if ax > s1_in:
                            s1_in = s1_in + a_att * (ax - s1_in)
                            c2 = a_att if h_in > 0 else a_rel
                            s2_in = s2_in + c2 * (s1_in - s2_in)
                            h_in = 4000
                        else:
                            if h_in > 0: h_in -= 1
                            else: s1_in = s1_in + a_rel * (ax - s1_in)
                            s2_in = s2_in + a_rel * (s1_in - s2_in)
                        gin = 1.0 / max(s2_in, 0.05)
                        ux = f32(x * gin)
                        if clip_val is not None:
                            if ux > clip_val: ux = clip_val
                            elif ux < -clip_val: ux = -clip_val
                        u_8k[k] = abs(ux) if nld == 1.0 else f32(3.8 * math.tanh(0.8 * ux))
                        env_in_arr[k] = s2_in

                    s_pre = run_t3(lib, hp1 + hp1 + lp1, u_8k, 512)
                    s1_o = env_out_init; s2_o = env_out_init; h_o = 0
                    s_g = array.array("f", [0.0] * K3)
                    for k in range(K3):
                        ax = abs(s_pre[k])
                        if ax > s1_o:
                            s1_o = s1_o + a_att * (ax - s1_o)
                            c2 = a_att if h_o > 0 else a_rel
                            s2_o = s2_o + c2 * (s1_o - s2_o)
                            h_o = 4000
                        else:
                            if h_o > 0: h_o -= 1
                            else: s1_o = s1_o + a_rel * (ax - s1_o)
                            s2_o = s2_o + a_rel * (s1_o - s2_o)
                        gout = env_in_arr[k] / max(s2_o, 0.05)
                        s_g[k] = f32(s_pre[k] * gout)

                    w = run_t3(lib, lp1, s_g, 512)
                    up = array.array("f", [0.0] * N3)
                    for k in range(K3): up[6 * k] = f32(6.0 * w[k])
                    pred = run_t3(lib, ell7, up, 512)
                    snr = oracle.compare_f32(m1, pred)["snr_db"]
                    if clip_val == 1.2 and env_out_init == 0.05: snr_c12_05 = snr
                    elif clip_val == 1.2 and env_out_init == 0.001: snr_c12_001 = snr
                    elif clip_val is None and env_out_init == 0.05: snr_nc_05 = snr
            print(f"  NLD={int(nld)} amp={amp:5.3f}: no_clip(i=.05)={snr_nc_05:6.2f}dB | clip1.2(i=.05)={snr_c12_05:6.2f}dB | clip1.2(i=.001)={snr_c12_001:6.2f}dB")

    # 2. Fit EXACT (H, tau_rel) on the 1.0s hold+release curve!
    print("\n=== 2. Fit exact (H, tau_rel) on 1.0s hold+release curve ===")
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

    best = (-1e9, None)
    for H in (3995, 4000, 4005, 4010, 4015, 4020, 4025):
        for tau in (0.495, 0.500, 0.501, 0.502, 0.503, 0.504, 0.505, 0.510):
            ar = 1.0 - math.exp(-1.0 / (8000.0 * tau))
            s1 = 0.001; s2 = 0.001; hold = 0; ev = []
            for x in y_8k_pr:
                ax = abs(x)
                if ax > s1:
                    s1 = s1 + a_att * (ax - s1)
                    c2 = a_att if hold > 0 else ar
                    s2 = s2 + c2 * (s1 - s2)
                    hold = H
                else:
                    if hold > 0: hold -= 1
                    else: s1 = s1 + ar * (ax - s1)
                    s2 = s2 + ar * (s1 - s2)
                ev.append(s2)
            sg = array.array("f", [f32(s_pre_pr[k] * 400.0 * ev[k]) for k in range(K2)])
            w = run_t3(lib, lp1, sg, 512)
            up = array.array("f", [0.0] * N2)
            for k in range(K2): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            snr = oracle.compare_f32(m1_pr[1440:], pred[1440:])["snr_db"]
            if snr > best[0]: best = (snr, (H, tau))
    print(f"  Best (H, tau): tail SNR = {best[0]:.2f} dB at H={best[1][0]}, tau={best[1][1]}")

    # Also test: what if s1 is NOT updated with ar when release, OR what if tau_rel = 0.500 and float32(exp(-1/4000))?!
    # Wait: check float32(exp(-1/4000)) vs float32(1 - exp(-1/4000))!
    # Wait: in float32, s1 = s1 * b + (1-b) * ax, where b = f32(exp(-1/4000)) = 0.9997500181198120!
    # Notice 1 - 0.9997500181 = 0.0002499819!
    # What about `a_rel = 1 - exp(-1/(tau*fs))` when `s2 = s2 + a_rel*(s1 - s2)` in float32?!
    # WAIT: What if `s1` and `s2` are updated in FLOAT32 (`f32`)?!
    # Let's check f32 arithmetic for H=4000, tau=0.500!
    ar32 = f32(1.0 - math.exp(-1.0 / 4000.0))
    b32 = f32(math.exp(-1.0 / 4000.0))
    s1 = f32(0.001); s2 = f32(0.001); hold = 0; ev = []
    for x in y_8k_pr:
        ax = abs(x)
        if ax > s1:
            s1 = f32(s1 + f32(a_att) * f32(ax - s1))
            c2 = f32(a_att) if hold > 0 else ar32
            s2 = f32(s2 + c2 * f32(s1 - s2))
            hold = 4000
        else:
            if hold > 0: hold -= 1
            else: s1 = f32(b32 * s1 + ar32 * ax)
            s2 = f32(b32 * s2 + ar32 * s1)
        ev.append(s2)
    sg = array.array("f", [f32(s_pre_pr[k] * 400.0 * ev[k]) for k in range(K2)])
    w = run_t3(lib, lp1, sg, 512)
    up = array.array("f", [0.0] * N2)
    for k in range(K2): up[6 * k] = f32(6.0 * w[k])
    pred = run_t3(lib, ell7, up, 512)
    print(f"  f32 (b32*s + ar32*x, H=4000): tail SNR = {oracle.compare_f32(m1_pr[1440:], pred[1440:])['snr_db']:.2f} dB")


if __name__ == "__main__":
    main()
