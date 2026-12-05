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

    # 1. Check impulse at n=0 with amp = 5e4 (y0 = 0.002461): print m1[n]/m0[n] for n=0..35,
    #    AND compare with our HP0+HP1+LP0 -> g -> LP1 model with a=0.848!
    im = array.array("f", [0.0] * (128 * 2))
    im[0] = 5e4; im[1] = 5e4
    m0 = run_mon3(im, 0)
    m1 = run_mon3(im, 1)
    y_lp = run_bqm(lib, lp4, array.array("f", [5e4] + [0.0]*127), 512)
    print("=== 1. Impulse amp=5e4: m1[n]/m0[n] for n=0..30 (note y_8k[k]!) ===")
    for n in range(30):
        k = n // 6
        extra = f"  (k={k}, y_8k={y_lp[6*k]:.5f})" if n % 6 == 0 else ""
        print(f"  n={n:2d}: m0={m0[n]:+.5e}  m1={m1[n]:+.5e}  m1/m0={m1[n]/m0[n]:+.7f}{extra}")

    # 2. WAIT A SECOND! Test impulse at n=0 with SMALLER amp = 2.0 (so y_8k[0] = 1e-7 << 0.001,
    #    and y_8k peaks at ~0.02 at k=8) — check BOTH models on that impulse!
    im2 = array.array("f", [0.0] * (600 * 2))
    im2[0] = 0.3; im2[1] = 0.3   # max |y_8k| = 0.00301 (< 0.05!)
    m1_i2 = run_mon3(im2, 1)
    xm2 = array.array("f", [0.3] + [0.0] * 599)
    y_lp2 = run_bqm(lib, lp4, xm2, 512)
    y_8k2 = [y_lp2[6 * k] for k in range(100)]
    v_8k2 = array.array("f", [abs(x) for x in y_8k2])
    s_pre2 = run_t3(lib, hp1 + hp1 + lp1, v_8k2, 512)

    print("\n=== 2. Small impulse amp=0.3 (peak y_8k = 0.00301): test a=0.848 vs a=0.00022946 ===")
    for a in (0.00022946, 0.5, 0.7, 0.8, 0.8333333, 0.848, 0.9, 1.0):
        e = 0.001; arr = []
        for x in y_8k2:
            ax = abs(x)
            if ax > e: e = e + a * (ax - e)
            arr.append(e)
        s_g = array.array("f", [f32(s_pre2[k] * 400.0 * arr[k]) for k in range(100)])
        w = run_t3(lib, lp1, s_g, 512)
        up = array.array("f", [0.0] * 600)
        for k in range(100): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        print(f"  a={a:.8f}: SNR = {oracle.compare_f32(m1_i2, pred)['snr_db']:7.2f} dB")

    # 3. WAIT A SECOND! What is g_tot(0) at k=0 when we VARY p5 (LP order = 2, 4, 6, 8) and p6 (HP order = 2, 4, 6, 8)
    #    and fc (fc = 100, 120, 230) and f_hi (p4 = 200, 375, 600) on amp = 1e5?!
    print("\n=== 3. Check (env0-0.001)/(y0-0.001) at k=0 when varying f_hi (p4) and p5 and p6!! ===")
    for f_hi in (200.0, 374.98126220703125, 600.0, 1000.0):
        im3 = array.array("f", [0.0] * 64)
        im3[0] = 1e5; im3[1] = 1e5
        m0_3 = oracle.deinterleave(oracle.run_box("VirtBass", im3, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 4, f_hi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        m1_3 = oracle.deinterleave(oracle.run_box("VirtBass", im3, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 4, f_hi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        y0 = 4.92299748e-8 * 1e5
        env0 = (m1_3[0] / m0_3[0]) / 400.0
        print(f"  f_hi={f_hi:6.1f}: g_tot(0)={m1_3[0]/m0_3[0]:.8f}  (env0-0.001)/(y0-0.001)={(env0-0.001)/(y0-0.001):.8f}")

    # 4. ALSO CHECK: On amp=1e5 (impulse at n=0), check if env_in is fed by |y_8k| OR by y_lp[n] BEFORE decimation!
    #    Put impulse at n=1,2,3,4,5 (NOT n=0!) with amp=1e5? Wait: at n=1..5, decim6 skips n=1..5!
    #    Better: put impulse at n=0 (amp=1e5, y_lp[0]=0.004923) vs impulse at n=1 (amp=1e5, y_lp[0]=0, y_lp[1]=0.004923, y_lp[6]=...)
    #    Even better: check exact env_in[0..30] on the small impulse amp=0.3 using nnls monotone fit at after_HP+LP0!
    from scipy.optimize import nnls
    N2 = 600; K2 = 100
    imp_k = array.array("f", [1.0] + [0.0] * (K2 - 1))
    h_post = run_t3(lib, lp1, imp_k, 512)
    up_h = array.array("f", [0.0] * N2)
    for k in range(K2): up_h[6 * k] = float(6.0 * h_post[k])
    h_tot = np.array(run_t3(lib, ell7, up_h, 512), dtype=np.float64)
    A = np.zeros((N2, K2), dtype=np.float64)
    for k in range(K2):
        A[6 * k:, k] = h_tot[:N2 - 6 * k] * s_pre2[k]
    rhs = np.array(m1_i2, dtype=np.float64) - 0.4 * np.sum(A, axis=1)
    AL = np.cumsum(A[:, ::-1], axis=1)[:, ::-1]
    dg, _ = nnls(AL, rhs)
    g_fit = 0.4 + np.cumsum(dg)
    resid = np.array(m1_i2, dtype=np.float64) - A @ g_fit
    snr_fit = 10 * np.log10(np.sum(np.array(m1_i2)**2) / np.sum(resid**2))
    print(f"\n=== 4. Monotone NNLS env_in[k] on small impulse amp=0.3 (SNR={snr_fit:.2f} dB) ===")
    for k in range(18):
        print(f"  k={k:2d}: y_8k={y_8k2[k]:+.6f}  env={g_fit[k]/400:.7f}")


if __name__ == "__main__":
    main()
