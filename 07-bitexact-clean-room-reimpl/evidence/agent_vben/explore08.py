import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp


def f32(x):
    return ctypes.c_float(x).value


def f32_hex(x):
    return hex(struct.unpack("I", struct.pack("f", float(x)))[0])


def main():
    N = 128
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0

    # Collect exact oracle h[0] for p3=4, p5=4, p6=4 at 8 frequencies (fc == fhi so ALL 4 sections share fc!)
    freqs = [20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 230.0]
    h0_44 = {}
    h2_22 = {}
    for f in freqs:
        h4 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
            ("VirtBass", 2, f), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, f), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        h0_44[f] = h4[0]
        h2 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
            ("VirtBass", 2, f), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, f), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0),
        ]), 2)[0]
        h2_22[f] = h2[2]

    print("=== Testing float32 coefficient formulas against h0_44 (p3=4,p5=4,p6=4) and h2_22 (p3=4,p5=2,p6=2) ===")
    sr = 48000.0
    sr_f = f32(sr)
    pi_f = f32(math.pi)
    sqrt2_f = f32(math.sqrt(2.0))

    def test_formula(name, fn_b0_hp, fn_a2_ap2, fn_a1_ap1):
        ulps44 = []
        ulps22 = []
        for f in freqs:
            b0 = fn_b0_hp(f)
            a2 = fn_a2_ap2(f)
            a1 = fn_a1_ap1(f)
            # Cascade order: HP, HP, AP_lo, AP_hi (or any order)
            p44 = f32(f32(f32(b0 * b0) * a2) * a2)
            p22 = f32(f32(f32(b0 * b0) * a1) * a1)
            u44 = abs(struct.unpack("I", struct.pack("f", p44))[0] - struct.unpack("I", struct.pack("f", h0_44[f]))[0])
            u22 = abs(struct.unpack("I", struct.pack("f", p22))[0] - struct.unpack("I", struct.pack("f", h2_22[f]))[0])
            ulps44.append(u44)
            ulps22.append(u22)
        print(f"  {name:34s}: max_ulp44={max(ulps44):2d} {ulps44} | max_ulp22={max(ulps22):2d} {ulps22}")

    # 1. Pure f64 bilinear tan -> quantize coeffs to f32
    def f1_hp(f):
        k = math.tan(math.pi * f / sr)
        return f32(1.0 / (1.0 + math.sqrt(2.0) * k + k * k))
    def f1_a2(f):
        k = math.tan(math.pi * f / sr)
        return f32((1.0 - math.sqrt(2.0) * k + k * k) / (1.0 + math.sqrt(2.0) * k + k * k))
    def f1_a1(f):
        k = math.tan(math.pi * f / sr)
        return f32((k - 1.0) / (k + 1.0))
    test_formula("f64 tan -> f32 coeffs", f1_hp, f1_a2, f1_a1)

    # 2. Pure f32 bilinear tanf
    def f2_hp(f):
        k = mp.libm.tanf(f32(f32(pi_f * f32(f)) / sr_f))
        d = f32(f32(1.0 + f32(sqrt2_f * k)) + f32(k * k))
        return f32(1.0 / d)
    def f2_a2(f):
        k = mp.libm.tanf(f32(f32(pi_f * f32(f)) / sr_f))
        k2 = f32(k * k)
        sk = f32(sqrt2_f * k)
        return f32(f32(f32(1.0 - sk) + k2) / f32(f32(1.0 + sk) + k2))
    def f2_a1(f):
        k = mp.libm.tanf(f32(f32(pi_f * f32(f)) / sr_f))
        return f32(f32(k - 1.0) / f32(k + 1.0))
    test_formula("f32 tanf bilinear", f2_hp, f2_a2, f2_a1)

    # 3. Pure f32 RBJ (w0 = 2*pi*f/sr, sinf/cosf)
    def f3_hp(f):
        w0 = f32(f32(f32(2.0 * pi_f) * f32(f)) / sr_f)
        c = mp.libm.cosf(w0)
        s = mp.libm.sinf(w0)
        alpha = f32(s / sqrt2_f)
        a0 = f32(1.0 + alpha)
        return f32(f32(f32(1.0 + c) * f32(0.5)) / a0)
    def f3_a2(f):
        w0 = f32(f32(f32(2.0 * pi_f) * f32(f)) / sr_f)
        s = mp.libm.sinf(w0)
        alpha = f32(s / sqrt2_f)
        return f32(f32(1.0 - alpha) / f32(1.0 + alpha))
    def f3_a1(f):
        # 1st order via sin/cos or tan
        w0 = f32(f32(f32(2.0 * pi_f) * f32(f)) / sr_f)
        c = mp.libm.cosf(w0)
        s = mp.libm.sinf(w0)
        return f32(f32(s - f32(1.0 + c)) / f32(s + f32(1.0 + c)))
    test_formula("f32 RBJ sinf/cosf", f3_hp, f3_a2, f3_a1)

    # 4. f32 cotangent c = 1/tanf(pi*f/sr) (very common in Butterworth!)
    def f4_hp(f):
        c = f32(1.0 / mp.libm.tanf(f32(pi_f * f32(f) / sr_f)))
        c2 = f32(c * c)
        a0 = f32(1.0 / f32(f32(1.0 + f32(sqrt2_f * c)) + c2))
        return f32(c2 * a0)
    def f4_a2(f):
        c = f32(1.0 / mp.libm.tanf(f32(pi_f * f32(f) / sr_f)))
        c2 = f32(c * c)
        sc = f32(sqrt2_f * c)
        return f32(f32(f32(1.0 - sc) + c2) / f32(f32(1.0 + sc) + c2))
    def f4_a1(f):
        c = f32(1.0 / mp.libm.tanf(f32(pi_f * f32(f) / sr_f)))
        return f32(f32(1.0 - c) / f32(1.0 + c))
    test_formula("f32 cotangent c=1/tanf", f4_hp, f4_a2, f4_a1)

    # 5. f32 c = cosf(pi*f/sr)/sinf(pi*f/sr)
    def f5_hp(f):
        arg = f32(pi_f * f32(f) / sr_f)
        c = f32(mp.libm.cosf(arg) / mp.libm.sinf(arg))
        c2 = f32(c * c)
        d = f32(f32(1.0 + f32(sqrt2_f * c)) + c2)
        return f32(c2 / d)
    def f5_a2(f):
        arg = f32(pi_f * f32(f) / sr_f)
        c = f32(mp.libm.cosf(arg) / mp.libm.sinf(arg))
        c2 = f32(c * c)
        sc = f32(sqrt2_f * c)
        return f32(f32(f32(1.0 - sc) + c2) / f32(f32(1.0 + sc) + c2))
    def f5_a1(f):
        arg = f32(pi_f * f32(f) / sr_f)
        c = f32(mp.libm.cosf(arg) / mp.libm.sinf(arg))
        return f32(f32(1.0 - c) / f32(1.0 + c))
    test_formula("f32 cot = cosf/sinf", f5_hp, f5_a2, f5_a1)

    # 6. Wait: what if c = 1/tan(pi*f/sr) in f64, OR bilinear with s-plane pole quantization in f32?!
    # s-plane pole p = -cos(theta) + j*sin(theta), bilinear z = (1 + p*k) / (1 - p*k),
    # a1 = -2*Re(z), a2 = |z|^2!
    def f6_hp(f):
        # z-plane roots computed in f32!
        k = mp.libm.tanf(f32(pi_f * f32(f) / sr_f))
        s = f32(0.7071067811865476)
        # p = (-s + j*s)*k; den = (1 + s*k)^2 + (s*k)^2
        sk = f32(s * k)
        # (1 - p) = (1 + sk) - j*sk
        d = f32(f32(f32(1.0 + sk) * f32(1.0 + sk)) + f32(sk * sk))
        return f32(1.0 / d)
    def f6_a2(f):
        k = mp.libm.tanf(f32(pi_f * f32(f) / sr_f))
        s = f32(0.7071067811865476)
        sk = f32(s * k)
        num = f32(f32(f32(1.0 - sk) * f32(1.0 - sk)) + f32(sk * sk))
        den = f32(f32(f32(1.0 + sk) * f32(1.0 + sk)) + f32(sk * sk))
        return f32(num / den)
    test_formula("f32 z-pole bilinear", f6_hp, f6_a2, f2_a1)

    # 7. Also check: what is h[0] for p3=4 vs p3=6 vs p3=8 with p5=4, p6=4?
    # Taking ratio h(p3=4, p5=4, p6=4) / h(p3=4, p5=2, p6=2) = (a2/a1)^2!
    print("\n=== Checking (h0_44 / h2_22) vs (a2 / a1)^2 (isolates AP1 vs AP2!) ===")
    for f in freqs:
        rat = h0_44[f] / h2_22[f]
        k = math.tan(math.pi * f / sr)
        a2 = (1.0 - math.sqrt(2.0) * k + k * k) / (1.0 + math.sqrt(2.0) * k + k * k)
        a1 = (k - 1.0) / (k + 1.0)
        exp_rat = (a2 / a1) ** 2
        print(f"  f={f:5.1f}: oracle_rat={rat:.10f} exp_rat={exp_rat:.10f} diff={rat-exp_rat:+.3e}")

    # 8. Isolate SINGLE AP2 by fixing fc=200, p3=4, p6=4 and varying ONLY f_hi (p4) with p5=4 vs p5=2!
    print("\n=== Isolating SINGLE AP(f_hi) by ratio h(f_hi) / h(f_hi_ref) ===")
    h_base = {}
    for p5 in (2, 4):
        h_base[p5] = {}
        for fhi in (20.0, 100.0, 200.0, 374.98126220703125, 500.0):
            ht = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
                ("VirtBass", 2, 100.0), ("VirtBass", 3, 4.0),
                ("VirtBass", 4, fhi), ("VirtBass", 5, float(p5)), ("VirtBass", 6, 4.0),
            ]), 2)[0]
            h_base[p5][fhi] = ht[1] if p5 == 2 else ht[0]
    for p5 in (2, 4):
        print(f"  --- p5={p5} (ratio to fhi=20.0) ---")
        k0 = math.tan(math.pi * 20.0 / sr)
        g0 = ((k0 - 1.0) / (k0 + 1.0)) if p5 == 2 else ((1.0 - math.sqrt(2.0) * k0 + k0 * k0) / (1.0 + math.sqrt(2.0) * k0 + k0 * k0))
        for fhi in (100.0, 200.0, 374.98126220703125, 500.0):
            k = math.tan(math.pi * fhi / sr)
            g = ((k - 1.0) / (k + 1.0)) if p5 == 2 else ((1.0 - math.sqrt(2.0) * k + k * k) / (1.0 + math.sqrt(2.0) * k + k * k))
            got_r = h_base[p5][fhi] / h_base[p5][20.0]
            exp_r = g / g0
            print(f"    fhi={fhi:8.3f}: got_r={got_r:.10f} exp_r={exp_r:.10f} diff={got_r-exp_r:+.3e}")


if __name__ == "__main__":
    main()
