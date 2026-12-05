import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def eval_ir_freq(h, f, sr=48000.0):
    w = -2.0 * math.pi * f / sr
    re = im = 0.0
    for n, x in enumerate(h):
        ang = w * n
        re += x * math.cos(ang)
        im += x * math.sin(ang)
    return complex(re, im)


def butt_lp_freq(f, fc, order, sr):
    # Evaluate digital LR(2*order) = Butt(order)^2 LP frequency response at sr
    k = math.tan(math.pi * fc / sr)
    z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
    z2 = z1 * z1
    H = 1.0 + 0j
    if order % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b0 = k * norm
        a1 = (k - 1.0) * norm
        H *= (b0 + b0 * z1) / (1.0 + a1 * z1)
    for j in range(order // 2):
        d = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order))
        k2 = k * k
        norm = 1.0 / (1.0 + d * k + k2)
        b0 = k2 * norm
        a1 = 2.0 * (k2 - 1.0) * norm
        a2 = (1.0 - d * k + k2) * norm
        H *= (b0 + 2.0 * b0 * z1 + b0 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return H * H


def main():
    N = 4096
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0
    imp_mid[1] = 1.0

    print("=== 1. Check m2[0..5] / m2[0] across fc=20, 100, 230 and p3=4, 6, 8 ===")
    for fc, p3 in [(20.0, 4.0), (100.0, 4.0), (230.0, 4.0), (100.0, 6.0), (230.0, 8.0)]:
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:256 * 2], block_size=512, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, p3)
        ]), 2)[0]
        r = [m2[i] / m2[0] for i in range(6)]
        print(f"  fc={fc:5.1f} p3={p3:.0f}: m2[0]={m2[0]:.6e} | m2[0..5]/m2[0] = {[round(x, 6) for x in r]}")

    print("\n=== 2. Check Monitor=2 frequency response divided by LR4_LP(fc) at sr=8000 vs sr=48000! ===")
    # Use fc=230, p3=4 so LP passband extends to 230 Hz and we can see the AA+AI filter response clearly!
    m2_230 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_20 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 20.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    print("  Ratio H_m2(fc=230) / H_LR4_LP(fc=230, sr=8000) vs (sr=48000):")
    for f in (20, 50, 100, 150, 200, 230, 300, 400, 500, 700, 1000, 1500, 2000, 2500, 3000, 3500):
        Hm = eval_ir_freq(m2_230, f)
        H8 = butt_lp_freq(f, 230.0, 2, 8000.0)
        H48 = butt_lp_freq(f, 230.0, 2, 48000.0)
        r8 = Hm / H8
        r48 = Hm / H48
        print(f"    f={f:5d} Hz: |Hm/LR4_8k|={20*math.log10(max(1e-30,abs(r8))):+8.4f} dB ph={math.degrees(cmath.phase(r8)):+7.2f} | |Hm/LR4_48k|={20*math.log10(max(1e-30,abs(r48))):+8.4f} dB ph={math.degrees(cmath.phase(r48)):+7.2f}")

    print("\n=== 3. Check ratio H_m2(fc=230) / H_m2(fc=100) vs LR4_LP(230)/LR4_LP(100) at sr=8000 vs sr=48000! ===")
    m2_100 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 100.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    for f in (50, 100, 200, 300, 500, 1000, 1500, 2000, 3000):
        rat_m = eval_ir_freq(m2_230, f) / eval_ir_freq(m2_100, f)
        rat_8 = butt_lp_freq(f, 230.0, 2, 8000.0) / butt_lp_freq(f, 100.0, 2, 8000.0)
        rat_48 = butt_lp_freq(f, 230.0, 2, 48000.0) / butt_lp_freq(f, 100.0, 2, 48000.0)
        err8 = 20 * math.log10(abs(rat_m / rat_8))
        err48 = 20 * math.log10(abs(rat_m / rat_48))
        ph8 = math.degrees(cmath.phase(rat_m / rat_8))
        ph48 = math.degrees(cmath.phase(rat_m / rat_48))
        print(f"    f={f:5d} Hz: err_vs_8k={err8:+8.4f} dB ({ph8:+7.3f} deg) | err_vs_48k={err48:+8.4f} dB ({ph48:+7.3f} deg)")

    print("\n=== 4. Check Monitor=3 (Wet!) first_nz for (p5, p6) in {(2,2), (2,4), (4,2), (4,4), (6,6)}! ===")
    for p5, p6 in [(2, 2), (2, 4), (4, 2), (4, 4), (6, 6)]:
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:256 * 2], block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6))
        ]), 2)[0]
        nz = [i for i, v in enumerate(m3) if v != 0.0][:8]
        print(f"  Mon=3 p5={p5}, p6={p6}: first_nz={nz[:6]}, vals={[f'{m3[i]:.3e}' for i in nz[:4]]}")

    print("\n=== 5. Check Monitor=2 with impulse at shift=0..5 to measure AA filter & AI filter! ===")
    # If x[n] = delta[n - s] (0 <= s < 6), then after AA filter and decimation by 6:
    #   d[0] = h_AA[-s] (0 for s > 0, h_AA[0] for s = 0!)
    #   d[1] = h_AA[6 - s] !!
    # So m2_s[0..5] = d[0] * b0_LP * h_AI[0..5] = 0 for s = 1..5!!
    for s in range(7):
        im = array.array("f", [0.0] * (64 * 2))
        im[2 * s] = 1.0
        im[2 * s + 1] = 1.0
        m2s = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        nz = [i for i, v in enumerate(m2s) if v != 0.0][:6]
        print(f"  imp shift={s}: first_nz={nz[:4]} | m2[0..11]={[f'{x:.3e}' for x in m2s[:12]]}")


if __name__ == "__main__":
    main()
