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


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)

    # Use p3=4, fc=230, p5=4, p6=4, NLD=1, 60Hz sine amp=0.003 (keeps y_lp in [0..0.003], env_out pinned at 0.05, g_in pinned at 20.0!)
    # Compare y_lp_8k[k] against g_tot[k] directly!
    # Wait: we can extract exact g_tot[k] at 8kHz by deconvolving ell7, OR by checking impulse response at k=0,1,2,3...
    # Even cleaner: feed a 60Hz sine amp=0.004 AND print exact y_lp_8k[k] alongside m1/m0!
    N = 1200  # 25 ms = 200 samples at 8kHz
    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
        xm[i] = v

    m0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = [y_lp[i] for i in range(0, N, 6)]
    bp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2 + butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    w0_8k = run_t3(lib, bp_8k, array.array("f", [abs(x) for x in y_8k]), 512)

    # Deconvolve m1 through ell7? Even simpler: remember ell7 has h_AI[0..5]!
    # So we can forward-substitute y_wet_8k[k] = (m1[6*k] - sum_{j<k} y_wet_8k[j]*h_AI[6*(k-j)]) / h_AI[0]
    # Wait: even simpler! Just feed our candidate env_in(y_8k) -> y_wet_8k = w0_8k * (20 * env_in / 0.05) -> ell7 and compare against m1!
    print("=== 1. Print y_8k[k] around crossing of 0.001 (k = 15..75) ===")
    for k in range(15, 75, 3):
        n = k * 6 + 26  # +26 for ell7 group delay
        if n < N and abs(m0[n]) > 1e-8:
            print(f"  k8={k:3d} (t={k/8.0:5.2f}ms): |y_8k|={abs(y_8k[k]):.7f} | g_approx(n+26)={m1[n]/m0[n]:.6f} -> env_approx={(m1[n]/m0[n])/400.0:.7f}")

    # 2. WAIT A SECOND! Look at k = 0, 1, 2, 3 on an IMPULSE!
    #    For a single impulse at n=0 with amp = 5e4 (y_8k[0] = 0.002461, y_8k[1] = 0.025, ...):
    #    Compute exact y_8k[0..5] and w0_8k[0..5], and forward-extract g_tot[0..5] from m1[0, 6, 12, 18, 24]!
    print("\n=== 2. Exact sample-by-sample g_tot[k] at k = 0, 1, 2, 3, 4 on impulse amp = 3e4 (NLD=1) ===")
    # Use small amp = 3e4 so y_8k[0] = 0.001477, y_8k[1] = 0.015, y_8k[2] = 0.045 (< 0.05!)
    # Compute exact ell7 impulse response h_ai[0..60]
    x_imp = array.array("f", [6.0] + [0.0] * 63)
    h_ai = run_t3(lib, ell7, x_imp, 512)

    for amp in (2.5e4, 3.0e4, 5.0e4):
        im = array.array("f", [0.0] * (64 * 2))
        im[0] = amp; im[1] = amp
        xm_i = array.array("f", [amp] + [0.0] * 63)
        m0_i = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        m1_i = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        yl_i = run_bqm(lib, lp4, xm_i, 512)
        y8_i = [yl_i[k * 6] for k in range(10)]
        # Deconvolve m0_i and m1_i through h_ai (exact at k=0..5 since h_ai[0] > 0!)
        d0 = []
        d1 = []
        for k in range(6):
            s0 = m0_i[6 * k] - sum(d0[j] * h_ai[6 * (k - j)] for j in range(k))
            s1 = m1_i[6 * k] - sum(d1[j] * h_ai[6 * (k - j)] for j in range(k))
            d0.append(s0 / h_ai[0])
            d1.append(s1 / h_ai[0])
        print(f"  --- amp={amp:.1e} ---")
        for k in range(5):
            gt = d1[k] / d0[k]
            print(f"    k={k}: y8={y8_i[k]:.7f} | d0={d0[k]:+.6e} | g_tot={gt:.8f} | env_in={gt/400.0:.8f} | d_env={(gt/400.0 - 0.001):.8e}")

    # 3. NOW TEST CANDIDATE ENVELOPE FOLLOWERS ON THE FULL 60Hz amp=0.004 WAVEFORM (m1)!
    print("\n=== 3. Fit exact attack/smooth envelope follower to 60Hz amp=0.004 (NLD=1) ===")
    # Test 1: Stage1 = peak-hold (instant or fast attack a1), Stage2 = 1-pole smooth (a2)?
    # Wait: if Stage1 is instant peak `if ax > s1: s1 = ax`, then at k=0, s2 = 0.001 + a2*(y0 - 0.001),
    # which would mean a2 = 0.0002295! Let's check if a1, a2 on k=0..4 gives a1 and a2 directly!
    # Wait: what if env_in is a **1-POLE ON `|x|` WITH ATTACK TIME CONSTANT** vs **2-STAGE**?!
    # Print m1[0..5] on amp=3e4 above will IMMEDIATELY tell us!


if __name__ == "__main__":
    main()
