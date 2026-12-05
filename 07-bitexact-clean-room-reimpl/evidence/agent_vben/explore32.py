import array
import ctypes
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]


def main():
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    h_ell0 = 6.0
    for s in ell7:
        h_ell0 *= s[0]
    print(f"ell7 h0*6 (f64) = {h_ell0:.10e}")

    # Collect exact m2[0] for p3=4 across 11 frequencies!
    freqs = [20.0, 30.0, 40.0, 50.0, 75.0, 100.0, 119.65323638916016, 150.0, 175.0, 200.0, 230.0]
    imp = array.array("f", [0.0] * (16 * 2))
    imp[0] = 1.0; imp[1] = 1.0
    m2_0 = {}
    for fc in freqs:
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", imp, block_size=512, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        m2_0[fc] = m2[0]

    print("\n=== 1. Compare m2[0] against candidate b0_LP formulas * h_ell0 ===")
    sr_f = f32(48000.0)
    pi_f = f32(math.pi)
    s2_f = f32(math.sqrt(2.0))

    def test_lp_formula(name, fn):
        rats = []
        for fc in freqs:
            b0 = fn(fc)
            pred = f32(f32(b0 * b0) * f32(h_ell0))
            rats.append(m2_0[fc] / pred)
        max_dev = max(abs(r - 1.0) for r in rats)
        print(f"  {name:34s}: max_dev={max_dev:.3e} | rats(20,50,100,119.65,200,230) = {[round(rats[i], 7) for i in (0,3,5,6,9,10)]}")

    # Compute exact a1, a2 via beta/gamma
    def get_a1_a2(fc):
        w0 = f32(f32(f32(2.0 * pi_f) * f32(fc)) / sr_f)
        sn, cs = mp.libm.sinf(w0), mp.libm.cosf(w0)
        alpha = f32(sn / s2_f)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        return w0, sn, cs, alpha, a1, a2

    test_lp_formula("(1 + a1 + a2) * 0.25", lambda fc: (lambda t: f32(f32(f32(1.0 + t[4]) + t[5]) * f32(0.25)))(get_a1_a2(fc)))
    test_lp_formula("(1 + a2 + a1) * 0.25", lambda fc: (lambda t: f32(f32(f32(1.0 + t[5]) + t[4]) * f32(0.25)))(get_a1_a2(fc)))
    test_lp_formula("(a2 + a1 + 1) * 0.25", lambda fc: (lambda t: f32(f32(f32(t[5] + t[4]) + 1.0) * f32(0.25)))(get_a1_a2(fc)))
    test_lp_formula("(0.5 + beta - gamma) * 0.5", lambda fc: (lambda t: (lambda b: f32(f32(f32(0.5 + b) - f32(f32(0.5 + b) * t[2])) * f32(0.5)))(f32(0.5 * t[5])))(get_a1_a2(fc)))
    test_lp_formula("((0.5 - gamma) + beta) * 0.5", lambda fc: (lambda t: (lambda b: f32(f32(f32(0.5 - f32(f32(0.5 + b) * t[2])) + b) * f32(0.5)))(f32(0.5 * t[5])))(get_a1_a2(fc)))
    test_lp_formula("(1 - cs) * (1 + a2) * 0.25", lambda fc: (lambda t: f32(f32(f32(1.0 - t[2]) * f32(1.0 + t[5])) * f32(0.25)))(get_a1_a2(fc)))
    test_lp_formula("(1 - cs) * 0.5 / (1 + alpha)", lambda fc: (lambda t: f32(f32(f32(1.0 - t[2]) * f32(0.5)) / f32(1.0 + t[3])))(get_a1_a2(fc)))
    test_lp_formula("f64 exact", lambda fc: (lambda k: f32((k * k) / (1.0 + math.sqrt(2.0) * k + k * k)))(math.tan(math.pi * fc / 48000.0)))

    # ALSO check if a1, a2 of LP are IDENTICAL to HP, or computed with `gamma = (0.5 + beta)*cos(w0)` + FMA!
    print("\n=== 2. Check exact ratio m2_0[fc] / h_ell0 -> implied b0_LP = sqrt(m2_0 / h_ell0) ===")
    for fc in freqs:
        b0_imp = math.sqrt(m2_0[fc] / h_ell0)
        _, sn, cs, alpha, a1, a2 = get_a1_a2(fc)
        b_1a1a2 = f32(f32(f32(1.0 + a1) + a2) * f32(0.25))
        b_1a2a1 = f32(f32(f32(1.0 + a2) + a1) * f32(0.25))
        b_1mcs = f32(f32(f32(1.0 - cs) * f32(1.0 + a2)) * f32(0.25))
        k = math.tan(math.pi * fc / 48000.0)
        b_64 = (k * k) / (1.0 + math.sqrt(2.0) * k + k * k)
        print(f"  fc={fc:7.2f}: imp={b0_imp:.9e} | (1+a1+a2)/4={b_1a1a2:.9e} ({b0_imp/b_1a1a2:.6f}) | (1+a2+a1)/4={b_1a2a1:.9e} ({b0_imp/b_1a2a1:.6f}) | (1-cs)(1+a2)/4={b_1mcs:.9e} ({b0_imp/b_1mcs:.6f}) | f64={b_64:.9e}")


if __name__ == "__main__":
    main()
