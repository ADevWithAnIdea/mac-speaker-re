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

    N1 = 600; K1 = 100
    im1 = array.array("f", [0.0] * (N1 * 2)); im1[0] = 0.3; im1[1] = 0.3
    xm1 = array.array("f", [0.3] + [0.0] * (N1 - 1))
    m0 = np.array(run_mon3(im1, 0), dtype=np.float64)
    m1 = np.array(run_mon3(im1, 1), dtype=np.float64)

    # 1. Check m0 vs our ALC=0 model on small_imp_0.3!
    y_lp = run_bqm(lib, lp4, xm1, 512)
    y_8k = [y_lp[6 * k] for k in range(K1)]
    v_8k = array.array("f", [abs(x) for x in y_8k])
    w0 = run_t3(lib, hp1 + hp1 + lp1 + lp1, v_8k, 512)
    up0 = array.array("f", [0.0] * N1)
    for k in range(K1): up0[6 * k] = f32(6.0 * w0[k])
    m0_pred = np.array(run_t3(lib, ell7, up0, 512), dtype=np.float64)
    print(f"m0 vs m0_pred SNR = {10*np.log10(np.sum(m0**2)/np.sum((m0-m0_pred)**2)):.2f} dB")

    # 2. Check m1[n] / m0[n] for k = 20..95!
    print("\n=== 2. m1[6k] / m0[6k] on small_imp_0.3 (k=20..90, step 5) ===")
    for k in range(20, 95, 5):
        n = 6 * k
        r = m1[n] / m0[n] if abs(m0[n]) > 1e-10 else float("nan")
        print(f"  k={k:2d}: m0={m0[n]:+.5e}  m1={m1[n]:+.5e}  m1/m0={r:.8f}  (env={r/400:.8f})")

    # 3. WAIT A SECOND! Check ratio m1_tail / m0_tail across amplitudes 0.2, 0.3, 0.5, 1.0, 2.0, 3.0!
    print("\n=== 3. Exact plateau env / peak(y_8k) across amplitudes (small_imp) ===")
    pk_unit = max(abs(x) for x in y_8k) / 0.3
    for amp in (0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0):
        im = array.array("f", [0.0] * (N1 * 2)); im[0] = amp; im[1] = amp
        o0 = np.array(run_mon3(im, 0), dtype=np.float64)
        o1 = np.array(run_mon3(im, 1), dtype=np.float64)
        # Least-squares ratio on tail n=300..540
        r = np.sum(o1[300:540] * o0[300:540]) / np.sum(o0[300:540]**2)
        env_p = r / 400.0
        pk_y = pk_unit * amp
        print(f"  amp={amp:4.2f} (pk_y={pk_y:.7f}): g_tail={r:.8f}  env_p={env_p:.8f}  env_p/pk_y={env_p/pk_y:.8f}")

    # 4. WAIT A SECOND! Test EXACT 1-pole vs 2-pole vs DIFFERENT attack on amp=0.3 AND amp=3.0 (where pk_y=0.0301)!
    #    For amp=3.0, 0.001 is tiny relative to 0.0301, so k=2..16 is almost ALL attack!
    im3 = array.array("f", [0.0] * (N1 * 2)); im3[0] = 3.0; im3[1] = 3.0
    m0_3 = np.array(run_mon3(im3, 0), dtype=np.float64)
    m1_3 = np.array(run_mon3(im3, 1), dtype=np.float64)
    y_8k_3 = [10.0 * x for x in y_8k]
    r3 = np.sum(m1_3[300:540] * m0_3[300:540]) / np.sum(m0_3[300:540]**2)
    env_p3 = r3 / 400.0
    # Solve 1-pole a1 that hits env_p3!
    lo, hi = 0.5, 0.999
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        s = 0.001
        for x in y_8k_3:
            if abs(x) > s: s = s + mid * (abs(x) - s)
        if s < env_p3: lo = mid
        else: hi = mid
    print(f"\n  For amp=3.0: env_p={env_p3:.8f}, pk_y={max(y_8k_3):.8f}, ratio={env_p3/max(y_8k_3):.8f} -> 1-pole a1={mid:.8f}")

    # 5. CHECK IF `env_p / pk_y` DEPENDS ON `amp` OR IS CONSTANT!
    #    Wait: ALSO check `env_p / pk_y` when we VARY `fc` (p2 = 60, 120, 230 Hz -> changes rise speed of y_8k!)
    print("\n=== 4. Exact plateau env / pk_y across fc = 60, 120, 230 Hz (amp scaled so pk_y ~ 0.03) ===")
    for fc, amp in ((60.0, 12.0), (120.0, 6.0), (230.0, 3.0)):
        im = array.array("f", [0.0] * (N1 * 2)); im[0] = amp; im[1] = amp
        o0 = np.array(run_mon3(im, 0, fc=fc), dtype=np.float64)
        o1 = np.array(run_mon3(im, 1, fc=fc), dtype=np.float64)
        lp_f = butt_lp_exact(fc, 2) * 2
        yl = run_bqm(lib, lp_f, array.array("f", [amp] + [0.0]*(N1-1)), 512)
        y8 = [yl[6 * k] for k in range(K1)]
        pk = max(abs(x) for x in y8)
        r = np.sum(o1[400:580] * o0[400:580]) / np.sum(o0[400:580]**2)
        env_p = r / 400.0
        # Solve 1-pole a1
        lo, hi = 0.1, 0.9999
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            s = 0.001
            for x in y8:
                if abs(x) > s: s = s + mid * (abs(x) - s)
            if s < env_p: lo = mid
            else: hi = mid
        print(f"  fc={fc:5.1f} Hz: pk_y={pk:.7f}, env_p={env_p:.7f}, env_p/pk={env_p/pk:.7f} -> 1-pole a1={mid:.7f}")


if __name__ == "__main__":
    main()
