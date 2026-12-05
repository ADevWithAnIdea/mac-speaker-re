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


def run_mon3(sig, alc, nld=3.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000

    # 1. Exact NLD=3 transfer curve f(x) using k=0 impulse with ALC=0!
    #    Compare NLD=3 output to NLD=1 output at n=0 (exact same linear chain h_lp[0]*h_bp[0]*6*h_ai[0]!)
    #    So m3_nld3[0] / m3_nld1[0] * y0 = f_nld3(y0) TO 7 SIGNIFICANT DIGITS!!
    print("=== 1. Exact NLD=3 curve f(x) via k=0 impulse ratio vs NLD=1 (ALC=0) ===")
    h_lp0 = 4.92299748e-8
    xs = [1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0]
    pts = []
    for y0 in xs:
        amp = y0 / h_lp0
        im = array.array("f", [0.0] * 64); im[0] = amp; im[1] = amp
        m_n1 = run_mon3(im, 0, nld=1.0)[0]
        m_n3 = run_mon3(im, 0, nld=3.0)[0]
        fx = (m_n3 / m_n1) * y0
        ref = 3.8 * math.tanh(0.8 * y0)
        pts.append((y0, fx))
        print(f"  x={y0:8.4f}: f(x)={fx:12.8f}  3.8*tanh(0.8x)={ref:12.8f}  diff={fx-ref:+.3e}  f(x)/x={fx/y0:.8f}")

    # Fit exact A*tanh(B*x) AND check exact A = f(10.0) and B = f'(0)/A!
    A_est = pts[-1][1]
    slope0 = pts[0][1] / pts[0][0]
    B_est = slope0 / A_est
    print(f"\n  Asymptote A = f(10) = {A_est:.9f}")
    print(f"  Slope at 0  = {slope0:.9f} -> B = slope/A = {B_est:.9f}")
    # Check residuals of A_est * tanh(B_est * x) AND other candidate curves (atan, x/sqrt(1+x^2), etc.)!
    print("\n  Check A_est * tanh(B_est * x) vs f(x):")
    for x, fx in pts:
        pred = A_est * math.tanh(B_est * x)
        print(f"    x={x:8.4f}: diff = {fx - pred:+.3e}")

    # 2. Check exact ALC=0 vs ALC=1 clipper on NLD=1 at k=0!
    print("\n=== 2. Does ALC=0 clip NLD=1 at 1.2? Check y0 = 0.5, 1.0, 1.2, 1.5, 2.0 ===")
    im_ref = array.array("f", [0.0] * 64); im_ref[0] = 0.1 / h_lp0; im_ref[1] = 0.1 / h_lp0
    m_ref = run_mon3(im_ref, 0, nld=1.0)[0] / 0.1
    for y0 in (0.5, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0, 5.0):
        im = array.array("f", [0.0] * 64); im[0] = y0 / h_lp0; im[1] = y0 / h_lp0
        m0 = run_mon3(im, 0, nld=1.0)[0]
        print(f"  ALC=0 NLD=1 y0={y0:4.1f}: out/unit = {m0/m_ref:.7f}")

    # 3. Measure EXACT (H, tau_rel) on the 1.0s hold+release curve!
    print("\n=== 3. Exact (H, tau_rel) grid search on 1.0s hold+release curve ===")
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)
    a_att = 1.0 - math.exp(-2.5)

    N2 = sr; K2 = N2 // 6
    s_pr = array.array("f", [0.0] * (N2 * 2))
    xm_pr = array.array("f", [0.0] * N2)
    s_pr[0] = 0.3; s_pr[1] = 0.3; xm_pr[0] = 0.3
    for i in range(960, N2):
        v = 1e-5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_pr[2 * i] = v; s_pr[2 * i + 1] = v; xm_pr[i] = v
    m0_pr = np.array(run_mon3(s_pr, 0, nld=1.0), dtype=np.float64)
    m1_pr = np.array(run_mon3(s_pr, 1, nld=1.0), dtype=np.float64)
    y_lp_pr = run_bqm(lib, lp4, xm_pr, 512)
    y_8k_pr = [y_lp_pr[6 * k] for k in range(K2)]

    # Measure oracle env directly in 10ms windows from t=480ms to t=980ms
    win_ks = []
    win_envs = []
    for k0 in range(3840, 7840, 80):
        i0 = 6 * k0
        r = np.sum(m1_pr[i0:i0+480] * m0_pr[i0:i0+480]) / np.sum(m0_pr[i0:i0+480]**2)
        win_ks.append(k0 + 40)
        win_envs.append(r / 400.0)
    win_envs = np.array(win_envs)

    # Fine 2D search for (H, a_rel) matching win_envs directly (SUPER FAST!)
    best = (1e9, None)
    for H in range(3995, 4015):
        for tau_ms in np.linspace(498.0, 504.0, 61):
            ar = 1.0 - math.exp(-1.0 / (8.0 * tau_ms))
            s1 = 0.001; s2 = 0.001; hold = 0
            ev = np.empty(K2)
            for k in range(K2):
                ax = abs(y_8k_pr[k])
                if ax > s1:
                    s1 = s1 + a_att * (ax - s1)
                    c2 = a_att if hold > 0 else ar
                    s2 = s2 + c2 * (s1 - s2)
                    hold = H
                else:
                    if hold > 0: hold -= 1
                    else: s1 = s1 + ar * (ax - s1)
                    s2 = s2 + ar * (s1 - s2)
                ev[k] = s2
            err = np.sqrt(np.mean((ev[win_ks] - win_envs)**2))
            if err < best[0]: best = (err, (H, tau_ms, ar))
    print(f"  Best direct fit: rms_err={best[0]:.3e} at H={best[1][0]}, tau_ms={best[1][1]:.3f}, a_rel={best[1][2]:.10f}")
    # Also test: what if s1 decays toward 0.0 instead of ax, OR what if tau1 != tau2?!
    for rel0 in (False, True):
        best2 = (1e9, None)
        for H in (3999, 4000, 4001, 4002, 4004, 4005, 4006):
            for ar_fac in np.linspace(0.990, 1.005, 31):
                ar = (1.0 - math.exp(-1.0 / 4000.0)) * ar_fac
                s1 = 0.001; s2 = 0.001; hold = 0
                ev = np.empty(K2)
                for k in range(K2):
                    ax = abs(y_8k_pr[k])
                    if ax > s1:
                        s1 = s1 + a_att * (ax - s1)
                        c2 = a_att if hold > 0 else ar
                        s2 = s2 + c2 * (s1 - s2)
                        hold = H
                    else:
                        if hold > 0: hold -= 1
                        else: s1 = s1 + ar * ((0.0 if rel0 else ax) - s1)
                        s2 = s2 + ar * (s1 - s2)
                    ev[k] = s2
                err = np.sqrt(np.mean((ev[win_ks] - win_envs)**2))
                if err < best2[0]: best2 = (err, (H, ar_fac, ar))
        print(f"  rel_to_zero={str(rel0):5s}: rms_err={best2[0]:.3e} at H={best2[1][0]}, ar_fac={best2[1][1]:.4f}, ar={best2[1][2]:.10f}")


if __name__ == "__main__":
    main()
