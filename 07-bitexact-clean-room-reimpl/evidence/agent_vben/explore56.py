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


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    N = 1800

    # Test 1: Determinism & amplitude scaling of tiny residual (m1 - 0.4*m0)
    s1 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 1e-4 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s1[2 * i] = v; s1[2 * i + 1] = v
    m1_a = run_mon3(s1, 1)
    m1_b = run_mon3(s1, 1)
    print("Determinism check (two runs of ALC=1):", oracle.compare_f32(m1_a, m1_b)["exact"])

    # Check if m1(amp=1e-4) == 10 * m1(amp=1e-5)!!
    s2 = array.array("f", [x * 0.1 for x in s1])
    m1_2 = run_mon3(s2, 1)
    m0_1 = run_mon3(s1, 0)
    m0_2 = run_mon3(s2, 0)
    print("Linearity ALC=0 (1e-4 vs 10*1e-5):", oracle.compare_f32(m0_1, array.array("f", [10.0 * x for x in m0_2]))["snr_db"], "dB")
    print("Linearity ALC=1 (1e-4 vs 10*1e-5):", oracle.compare_f32(m1_a, array.array("f", [10.0 * x for x in m1_2]))["snr_db"], "dB")

    # Test 2: Shift-invariance test on 60 Hz amp=0.004!
    # Shift input by D_8k = 0, 1, 5, 10, 16, 32 samples at 8 kHz (D_48k = 6*D_8k)
    print("\n=== Test 2: Shift invariance of ALC=1 at 8 kHz shifts (60 Hz, amp=0.004, NLD=1) ===")
    s_base = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_base[2 * i] = v; s_base[2 * i + 1] = v
    m_base = run_mon3(s_base, 1)
    for d8 in (1, 4, 8, 10, 16, 32):
        d48 = 6 * d8
        s_sh = array.array("f", [0.0] * (N * 2))
        for i in range(d48, N):
            v = 0.004 * math.sin(2.0 * math.pi * 60.0 * (i - d48) / sr)
            s_sh[2 * i] = v; s_sh[2 * i + 1] = v
        m_sh = run_mon3(s_sh, 1)
        c = oracle.compare_f32(m_base[:N - d48], m_sh[d48:])
        print(f"  shift d8={d8:2d} (d48={d48:3d}): exact={c['exact']}, max_ulp={c['max_ulp']}, snr={c['snr_db']:.2f} dB")

    # Test 3: Look at m1/m0 for a CLEAN SQUARE-MODULATED 250 Hz CARRIER or PURE 150 Hz vs 60 Hz vs 30 Hz!
    # Wait: even better! Use a 1-sample-wide burst at k=0..5? No, use a STEP of amplitude A at n=0 PLUS
    # a 150 Hz sine of amplitude 0.0002 (so y_8k stays near A, and 150 Hz produces a strong 300 Hz carrier in Wet_BP!)
    print("\n=== Test 3: DC step A=0.004 + tiny 150 Hz carrier (0.0002) -> measure carrier envelope directly! ===")
    # Run with +carrier and -carrier and subtract to cancel the DC step transient in Wet_BP!
    N3 = 1800
    s_p = array.array("f", [0.0] * (N3 * 2))
    s_m = array.array("f", [0.0] * (N3 * 2))
    s_c = array.array("f", [0.0] * (N3 * 2))
    for i in range(N3):
        dc = 0.004
        car = 0.0001 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        # Note: after LR_LP, y_8k(dc) > 0.0001 for k >= 6, so |dc + car| = dc + car and |dc - car| = dc - car!
        # Wait: at k=0..5, dc is tiny, so start carrier at i=0 and dc at i=0, check y_8k!
        s_p[2 * i] = dc + car; s_p[2 * i + 1] = dc + car
        s_m[2 * i] = dc - car; s_m[2 * i + 1] = dc - car
        s_c[2 * i] = car;      s_c[2 * i + 1] = car

    m1_p = np.array(run_mon3(s_p, 1), dtype=np.float64)
    m1_m = np.array(run_mon3(s_m, 1), dtype=np.float64)
    m0_p = np.array(run_mon3(s_p, 0), dtype=np.float64)
    m0_m = np.array(run_mon3(s_m, 0), dtype=np.float64)
    # Wait: let's also do quadrature (cos carrier) so sin^2 + cos^2 has NO zero crossings!
    s_cp = array.array("f", [0.0] * (N3 * 2))
    s_cm = array.array("f", [0.0] * (N3 * 2))
    for i in range(N3):
        dc = 0.004
        car = 0.0001 * math.cos(2.0 * math.pi * 150.0 * i / sr)
        s_cp[2 * i] = dc + car; s_cp[2 * i + 1] = dc + car
        s_cm[2 * i] = dc - car; s_cm[2 * i + 1] = dc - car
    m1_cp = np.array(run_mon3(s_cp, 1), dtype=np.float64)
    m1_cm = np.array(run_mon3(s_cm, 1), dtype=np.float64)
    m0_cp = np.array(run_mon3(s_cp, 0), dtype=np.float64)
    m0_cm = np.array(run_mon3(s_cm, 0), dtype=np.float64)

    # Difference cancels DC step response and leaves pure 150 Hz carrier modulated by g_tot(t)!
    d0_s = 0.5 * (m0_p - m0_m)
    d1_s = 0.5 * (m1_p - m1_m)
    d0_c = 0.5 * (m0_cp - m0_cm)
    d1_c = 0.5 * (m1_cp - m1_cm)

    env0 = np.sqrt(d0_s**2 + d0_c**2)
    env1 = np.sqrt(d1_s**2 + d1_c**2)
    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, array.array("f", [0.004] * N3), 512)
    for k in range(0, 80, 2):
        n = 6 * k
        r = env1[n] / env0[n] if env0[n] > 1e-12 else 0.0
        # Also phase difference!
        ang0 = math.atan2(d0_s[n], d0_c[n])
        ang1 = math.atan2(d1_s[n], d1_c[n])
        dang = (ang1 - ang0 + math.pi) % (2 * math.pi) - math.pi
        print(f"  k={k:2d} (n={n:3d}): y_dc={y_lp[n]:.6f}  g_env={r:.6f} (env={r/400:.6f})  dphase={math.degrees(dang):+6.2f} deg")


if __name__ == "__main__":
    main()
