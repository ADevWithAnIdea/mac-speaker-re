import array
import cmath
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp


def f32(x): return ctypes.c_float(x).value


def poly_mul(p, q):
    out = [0.0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def eval_ir_freq(h, f, sr=48000.0):
    w = -2.0 * math.pi * f / sr
    re = im = 0.0
    for n, x in enumerate(h):
        ang = w * n
        re += x * math.cos(ang)
        im += x * math.sin(ang)
    return complex(re, im)


def main():
    # Compute exact denominator of LR4_LP at fc=230 Hz (2x Butt2_LP)!
    fc = 230.0
    sr = 48000.0
    w0 = f32(f32(2.0 * f32(math.pi)) * f32(fc) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    alpha = f32(sn / f32(math.sqrt(2.0)))
    a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
    a1 = f32(-cs * f32(1.0 + a2))
    # Also compute exact f64 denominator to compare!
    k = math.tan(math.pi * fc / sr)
    d = 1.0 + math.sqrt(2.0) * k + k * k
    a1_64 = 2.0 * (k * k - 1.0) / d
    a2_64 = (1.0 - math.sqrt(2.0) * k + k * k) / d

    # Denominator of LR4 = (1 + a1 z^-1 + a2 z^-2)^2
    a_poly = poly_mul([1.0, a1_64, a2_64], [1.0, a1_64, a2_64])
    print("a_poly =", [f"{x:.10f}" for x in a_poly])

    # Feed x = scale * a_poly into Monitor=2 (p3=4, fc=230)!
    # Note: y_LR4_LP has b0^2 * [1, 4, 6, 4, 1], which is ZERO at n=5, 6, 7, ...!
    # Wait: scale = 1e6 so b0^2 * scale ~ 0.0005 (Wait: check max|x| = 6e6, totally fine in float32!)
    N = 1024
    scale = 1e6
    sig = array.array("f", [0.0] * (N * 2))
    for i, c in enumerate(a_poly):
        sig[2 * i] = scale * c
        sig[2 * i + 1] = scale * c

    h_ai_raw = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    h_ai_bs1 = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    # Normalize by DC gain (which should be 6 * b0_LR4 * scale? Let's check!)
    b0_lp = (k * k / d) ** 2
    dc_sum = sum(h_ai_raw)
    print(f"b0_lp*scale = {b0_lp * scale:.10e}, dc_sum = {dc_sum:.10e}, dc_sum / (b0_lp*scale) = {dc_sum / (b0_lp * scale):.8f}")
    # Normalize so DC gain = 6.0 (standard 6x interpolator has DC gain = 6!)
    h_ai = [x / (b0_lp * scale) for x in h_ai_raw]
    print(f"h_ai[0] = {h_ai[0]:.10e}")
    print("h_ai[0..23]:")
    for i in range(0, 24, 6):
        print(f"  [{i:2d}..{i+5:2d}]: " + " ".join(f"{x:+.7f}" for x in h_ai[i:i + 6]))
    print("h_ai[24..47]:")
    for i in range(24, 48, 6):
        print(f"  [{i:2d}..{i+5:2d}]: " + " ".join(f"{x:+.7f}" for x in h_ai[i:i + 6]))

    # Verify cancellation: compare h_ai from fc=230 vs fc=100!
    k1 = math.tan(math.pi * 100.0 / sr)
    d1 = 1.0 + math.sqrt(2.0) * k1 + k1 * k1
    a_poly1 = poly_mul([1.0, 2.0 * (k1 * k1 - 1.0) / d1, (1.0 - math.sqrt(2.0) * k1 + k1 * k1) / d1],
                       [1.0, 2.0 * (k1 * k1 - 1.0) / d1, (1.0 - math.sqrt(2.0) * k1 + k1 * k1) / d1])
    sig1 = array.array("f", [0.0] * (N * 2))
    for i, c in enumerate(a_poly1):
        sig1[2 * i] = 1e7 * c
        sig1[2 * i + 1] = 1e7 * c
    h_ai1_raw = oracle.deinterleave(oracle.run_box("VirtBass", sig1, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 100.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    b0_lp1 = (k1 * k1 / d1) ** 2
    h_ai1 = [x / (b0_lp1 * 1e7) for x in h_ai1_raw]
    max_d = max(abs(a - b) for a, b in zip(h_ai[:256], h_ai1[:256]))
    print(f"\nVerification: max |h_ai(fc=230) - h_ai(fc=100)| on [0..255] = {max_d:.3e}")

    # Print exact frequency response of h_ai (normalized to DC=1, i.e. divided by 6)!
    print("\n=== Frequency response of pure H_AI (DC normalized to 0 dB) ===")
    h_ai_norm = [x / 6.0 for x in h_ai]
    for f in (0, 200, 500, 800, 1000, 1200, 1400, 1600, 1800, 1900, 2000, 2100, 2200, 2400, 2600, 3000, 3500, 4000, 5000, 6000, 8000, 12000, 16000, 20000):
        H = eval_ir_freq(h_ai_norm, f)
        print(f"  f={f:5d} Hz: |H_AI|={20*math.log10(max(1e-30, abs(H))):+8.3f} dB, ph={math.degrees(cmath.phase(H)):+7.2f} deg")

    # Check tail decay of h_ai (is it IIR or FIR?)
    print("\n=== Tail energy of h_ai ===")
    for pos in (32, 64, 128, 256, 512, 768, 900):
        print(f"  max |h_ai[{pos}:{pos+32}]| = {max(abs(x) for x in h_ai[pos:pos+32]):.3e}")

    # Check bs=1 vs bs=512 on h_ai_raw!
    c_bs = oracle.compare_f32(h_ai_raw, h_ai_bs1)
    print("\n=== bs=1 vs bs=512 on pure h_ai ===")
    print(" ", oracle.fmt_cmp("", c_bs))


if __name__ == "__main__":
    main()
