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

    # 1. Test on small impulse amp=0.3: compare s1[k] with NO delay vs 1-sample first-attack delay vs 1-sample ALL delay!
    N = 600; K = 100
    im2 = array.array("f", [0.0] * (N * 2))
    im2[0] = 0.3; im2[1] = 0.3
    m1_i2 = run_mon3(im2, 1)
    xm2 = array.array("f", [0.3] + [0.0] * (N - 1))
    y_lp2 = run_bqm(lib, lp4, xm2, 512)
    y_8k2 = [y_lp2[6 * k] for k in range(K)]
    v_8k2 = array.array("f", [abs(x) for x in y_8k2])
    s_pre2 = run_t3(lib, hp1 + hp1 + lp1, v_8k2, 512)

    def eval_env(env, s_pre, m1_ref):
        s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(len(env))])
        w = run_t3(lib, lp1, s_g, 512)
        up = array.array("f", [0.0] * (len(env) * 6))
        for k in range(len(env)): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        return oracle.compare_f32(m1_ref, pred)["snr_db"]

    print("=== 1. Small impulse amp=0.3: Test 1-sample delay vs mode-switch vs 2-stage ===")
    for a in (0.8333333, 0.85, 0.9, 0.9179, 0.95, 1.0):
        # Standard 1-pole attack
        e = 0.001; env0 = []
        for x in y_8k2:
            ax = abs(x)
            if ax > e: e = e + a * (ax - e)
            env0.append(e)
        # Shifted by 1 sample (use e_prev BEFORE updating!)
        env_d1 = [0.001] + env0[:-1]
        # Mode switch: s1 updates with a; s2 uses a_rel=0.00025 if not prev_att else 1.0 (or s1)
        s1 = 0.001; s2 = 0.001; prev_att = False; env_ms = []
        for x in y_8k2:
            ax = abs(x)
            att = ax > s1
            if att: s1 = s1 + a * (ax - s1)
            if prev_att:
                s2 = s1
            else:
                s2 = s2 + 0.00027535 * (s1 - s2)
            env_ms.append(s2)
            prev_att = att
        print(f"  a={a:.6f}: direct={eval_env(env0, s_pre2, m1_i2):6.2f}dB | d1(use old)={eval_env(env_d1, s_pre2, m1_i2):6.2f}dB | mode_sw={eval_env(env_ms, s_pre2, m1_i2):6.2f}dB")

    # 2. WAIT A SECOND! Test DOUBLE IMPULSE: 0.3 at n=0 (peak ~0.003 at k=16), then 0.6 at n=180 (k=30, peak ~0.006 at k=46)!
    #    Use NNLS monotone fit to see exact env[k] at BOTH attacks!
    from scipy.optimize import nnls
    im_dbl = array.array("f", [0.0] * (N * 2))
    im_dbl[0] = 0.3; im_dbl[1] = 0.3
    im_dbl[360] = 0.6; im_dbl[361] = 0.6  # n=180 -> k=30
    m1_dbl = run_mon3(im_dbl, 1)
    xm_dbl = array.array("f", [0.0] * N)
    xm_dbl[0] = 0.3; xm_dbl[180] = 0.6
    y_lp_d = run_bqm(lib, lp4, xm_dbl, 512)
    y_8k_d = [y_lp_d[6 * k] for k in range(K)]
    v_8k_d = array.array("f", [abs(x) for x in y_8k_d])
    s_pre_d = run_t3(lib, hp1 + hp1 + lp1, v_8k_d, 512)

    imp_k = array.array("f", [1.0] + [0.0] * (K - 1))
    h_post = run_t3(lib, lp1, imp_k, 512)
    up_h = array.array("f", [0.0] * N)
    for k in range(K): up_h[6 * k] = float(6.0 * h_post[k])
    h_tot = np.array(run_t3(lib, ell7, up_h, 512), dtype=np.float64)
    A = np.zeros((N, K), dtype=np.float64)
    for k in range(K):
        A[6 * k:, k] = h_tot[:N - 6 * k] * s_pre_d[k]
    rhs = np.array(m1_dbl, dtype=np.float64) - 0.4 * np.sum(A, axis=1)
    AL = np.cumsum(A[:, ::-1], axis=1)[:, ::-1]
    dg, _ = nnls(AL, rhs)
    g_fit = 0.4 + np.cumsum(dg)
    resid = np.array(m1_dbl, dtype=np.float64) - A @ g_fit
    snr_fit = 10 * np.log10(np.sum(np.array(m1_dbl)**2) / np.sum(resid**2))
    print(f"\n=== 2. Double impulse (0.3 at k=0, 0.6 at k=30) NNLS env (SNR={snr_fit:.2f} dB) ===")
    for k in list(range(6, 18)) + list(range(35, 50)):
        print(f"  k={k:2d}: y_8k={y_8k_d[k]:+.6f}  env={g_fit[k]/400:.7f}")

    # 3. WAIT A SECOND! Check WHY a=0.00022946 happened at k=0!
    #    Check exact g_tot(0) for amp=1e5 when we ALSO vary p3 (LP48k order = 2, 4, 6, 8) and fc (120, 230)!
    #    Wait: what if env_in is updated by a 2-pole filter OR what if g_out is smoothed by a 1-pole filter?!
    #    HOLD ON! If g_out itself is smoothed, check m1[0..5] vs m1[6..11] on amp=5e4!
    #    Even better: check g_tot(0) for a STEP at k=0 vs impulse at k=0!
    #    At n=0, step and impulse are IDENTICAL! What about k=1 when y_8k[0]=0.01 and y_8k[1]=0.01?!
    #    We can MAKE y_8k[0] = 0.01 and y_8k[1] = 0.01 by solving for x[0], x[6]!
    #    Even simpler: measure EXACT g_tot[0..5] on amp=1e5? No, on amp=1e5, y_8k[1]=2.7 > 0.05!
    #    WAIT: What if we set fc = 230 and cancel y_8k[1] with a negative sample at x[1] so y_8k stays in [0.005, 0.02]?!
    print("\n=== 3. Exact 60 Hz amp=0.004 test of direct vs d1 vs mode_sw ===")
    N6 = 1800; K6 = 300
    s60 = array.array("f", [0.0] * (N6 * 2))
    xm6 = array.array("f", [0.0] * N6)
    for i in range(N6):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v; xm6[i] = v
    m1_6 = run_mon3(s60, 1)
    y_lp6 = run_bqm(lib, lp4, xm6, 512)
    y_8k6 = [y_lp6[6 * k] for k in range(K6)]
    v_8k6 = array.array("f", [abs(x) for x in y_8k6])
    s_pre6 = run_t3(lib, hp1 + hp1 + lp1, v_8k6, 512)
    for a in (0.8333333, 0.85, 0.9, 0.95, 1.0):
        e = 0.001; env0 = []
        for x in y_8k6:
            ax = abs(x)
            if ax > e: e = e + a * (ax - e)
            env0.append(e)
        env_d1 = [0.001] + env0[:-1]
        s1 = 0.001; s2 = 0.001; prev_att = False; env_ms = []
        for x in y_8k6:
            ax = abs(x)
            att = ax > s1
            if att: s1 = s1 + a * (ax - s1)
            s2 = s1 if prev_att else (s2 + 0.00027535 * (s1 - s2))
            env_ms.append(s2)
            prev_att = att
        print(f"  a={a:.6f}: direct={eval_env(env0, s_pre6, m1_6):6.2f}dB | d1={eval_env(env_d1, s_pre6, m1_6):6.2f}dB | mode_sw={eval_env(env_ms, s_pre6, m1_6):6.2f}dB")


if __name__ == "__main__":
    main()
