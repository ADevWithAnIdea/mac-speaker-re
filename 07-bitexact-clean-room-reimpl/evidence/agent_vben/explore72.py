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

    # 1. Check NLD=3 odd symmetry (y0 < 0 vs y0 > 0)
    h_lp0 = 4.92299748e-8
    print("=== 1. Check NLD=3 negative symmetry ===")
    for y0 in (0.1, 0.5, 1.0, 2.0):
        amp = y0 / h_lp0
        im_p = array.array("f", [0.0] * 64); im_p[0] = amp; im_p[1] = amp
        im_m = array.array("f", [0.0] * 64); im_m[0] = -amp; im_m[1] = -amp
        mp = run_mon3(im_p, 0, nld=3.0)[0]
        mm = run_mon3(im_m, 0, nld=3.0)[0]
        print(f"  y0=±{y0:3.1f}: m(+y0)={mp:+.8e}, m(-y0)={mm:+.8e}, sum={mp+mm:+.2e}")

    # 2. Measure EXACT initial hold H_init on 2-second tiny sine (amp = 1e-4, y_8k < 0.001 ALWAYS)!
    print("\n=== 2. Exact H_init & a_rel on 1.2s tiny sine (amp=1e-4, never attacks!) ===")
    N_t = int(1.2 * sr); K_t = N_t // 6
    s_t = array.array("f", [0.0] * (N_t * 2))
    xm_t = array.array("f", [0.0] * N_t)
    for i in range(N_t):
        v = 1e-4 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_t[2 * i] = v; s_t[2 * i + 1] = v; xm_t[i] = v
    m0_t = np.array(run_mon3(s_t, 0, nld=1.0), dtype=np.float64)
    m1_t = np.array(run_mon3(s_t, 1, nld=1.0), dtype=np.float64)
    y_lp_t = run_bqm(lib, lp4, xm_t, 512)
    y_8k_t = [y_lp_t[6 * k] for k in range(K_t)]
    v_8k_t = array.array("f", [abs(x) for x in y_8k_t])
    s_pre_t = run_t3(lib, hp1 + hp1 + lp1, v_8k_t, 512)

    # Print exact ratio m1/m0 every 2ms around t = 490..520 ms!
    for t_ms in (480, 490, 496, 498, 500, 502, 504, 506, 510, 520, 600, 800, 1000):
        i0 = int(t_ms * 48)
        r = np.sum(m1_t[i0:i0+96] * m0_t[i0:i0+96]) / np.sum(m0_t[i0:i0+96]**2)
        print(f"  t={t_ms:4d}ms: g_tot={r:.8f} (env={r/400:.8f})")

    # Now run forward sim on tiny sine sweeping H_init = 3995..4005 and a_rel!
    a_att = 1.0 - math.exp(-2.5)
    for H_init in (0, 3998, 3999, 4000, 4001, 4002):
        for tau in (0.500, 0.501, 0.502):
            ar = 1.0 - math.exp(-1.0 / (8000.0 * tau))
            s1 = 0.001; s2 = 0.001; hold = H_init
            sg = array.array("f", [0.0] * K_t)
            for k in range(K_t):
                ax = abs(y_8k_t[k])
                if ax > s1:
                    s1 = s1 + a_att * (ax - s1)
                    c2 = a_att if hold > 0 else ar
                    s2 = s2 + c2 * (s1 - s2)
                    hold = 4000
                else:
                    if hold > 0: hold -= 1
                    else: s1 = s1 + ar * (ax - s1)
                    s2 = s2 + ar * (s1 - s2)
                sg[k] = f32(s_pre_t[k] * 400.0 * s2)
            w = run_t3(lib, lp1, sg, 512)
            up = array.array("f", [0.0] * N_t)
            for k in range(K_t): up[6 * k] = f32(6.0 * w[k])
            pred = run_t3(lib, ell7, up, 512)
            snr = oracle.compare_f32(array.array("f", m1_t), pred)["snr_db"]
            if snr > 80.0 or H_init == 4000:
                print(f"  tiny_sine H_init={H_init:4d}, tau={tau:.3f}: SNR = {snr:7.2f} dB")

    # 3. WAIT A SECOND! Look at WHY H_init = 4000 worked on tiny_sine!
    #    If hold starts at 4000 (NOT 0!) at k = 0, wait: WHY did k = 0 on amp = 5e4 use a_rel?!
    #    WAIT A MINUTE!!
    #    HOLD EVERYTHING!!
    #    At k = 0, hold WAS 4000 (so tiny_sine held for 500ms before decaying!!)!
    #    THEN WHY DID k = 0 AND k = 7 USE `a_rel` ON THEIR FIRST ATTACK SAMPLE?!
    #    Wait: check tiny_sine at t = 498ms vs 502ms right in the output above!!

    # 4. Also check 1.0s small_imp_0.3 tail for H = 4000..4010 step 1!
    print("\n=== 3. Exact H (4000..4010) on small_imp_0.3 1.0s tail ===")
    N2 = sr; K2 = N2 // 6
    s_pr = array.array("f", [0.0] * (N2 * 2))
    xm_pr = array.array("f", [0.0] * N2)
    s_pr[0] = 0.3; s_pr[1] = 0.3; xm_pr[0] = 0.3
    for i in range(960, N2):
        v = 1e-5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_pr[2 * i] = v; s_pr[2 * i + 1] = v; xm_pr[i] = v
    m1_pr = run_mon3(s_pr, 1, nld=1.0)
    y_lp_pr = run_bqm(lib, lp4, xm_pr, 512)
    y_8k_pr = [y_lp_pr[6 * k] for k in range(K2)]
    v_8k_pr = array.array("f", [abs(x) for x in y_8k_pr])
    s_pre_pr = run_t3(lib, hp1 + hp1 + lp1, v_8k_pr, 512)
    ar = 1.0 - math.exp(-1.0 / 4000.0)
    for H in range(4000, 4012):
        s1 = 0.001; s2 = 0.001; hold = 0
        sg = array.array("f", [0.0] * K2)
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
            sg[k] = f32(s_pre_pr[k] * 400.0 * s2)
        w = run_t3(lib, lp1, sg, 512)
        up = array.array("f", [0.0] * N2)
        for k in range(K2): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        snr = oracle.compare_f32(m1_pr[1440:], pred[1440:])["snr_db"]
        print(f"  H={H}: tail SNR = {snr:7.2f} dB")


if __name__ == "__main__":
    main()
