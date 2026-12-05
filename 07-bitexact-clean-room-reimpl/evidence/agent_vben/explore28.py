import array
import cmath
import math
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


def butt_lp_freq(f, fc, order, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
    z2 = z1 * z1
    H = 1.0 + 0j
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
    imp_mid[0] = 1.0; imp_mid[1] = 1.0
    m2 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    print("=== 1. Fine passband scan of H_AI = H_m2 / H_LR4_48k (0..2500 Hz, step 50 Hz) ===")
    for f in range(50, 2550, 50):
        Hm = eval_ir_freq(m2, f)
        Hl = butt_lp_freq(f, 230.0, 2, 48000.0)
        r = Hm / Hl
        db = 20.0 * math.log10(max(1e-30, abs(r)))
        ph = math.degrees(cmath.phase(r))
        bar = "#" * max(0, int((db + 1.5) * 20))
        print(f"  f={f:4d} Hz: {db:+8.4f} dB  ph={ph:+7.2f}  {bar}")

    print("\n=== 2. Check Monitor=2 with sine waves at 4000, 5000, 6000, 8000 Hz? ===")
    # Even better: check Monitor=3 with a pure 60 Hz sine (ALC=0, NLD=3) to see the ENTIRE wet path topology too!
    # Wait: first check exact `lp_m` (Monitor=1 with p7=-100, p8=0 minus HP_side) vs `Monitor=2`!
    imp_s = array.array("f", [0.0] * (N * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    dry_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)
    ]), 2)[0]
    hp_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512), 2)[0]
    lp_st = array.array("f", [a - b for a, b in zip(dry_st, hp_st)])
    m2_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 1, 2.0)
    ]), 2)[0]

    print("\n=== 3. Ratio H(lp_st) / H(m2_st) across 20..250 Hz (isolates what happens AFTER Monitor=2 in dry low path!) ===")
    # Expected: AP3(fc) * AP3(fhi) at 8 kHz or 48 kHz!
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    def ap3_freq(f, f0, sr):
        # 3rd-order Butterworth allpass WITH 1-sample delay on the 1st-order section!
        k = math.tan(math.pi * f0 / sr)
        z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
        z2 = z1 * z1
        # 1st order: (0 + a1*z1 + z2)/(1 + a1*z1)
        a1_1 = (k - 1.0) / (k + 1.0)
        H1 = (a1_1 * z1 + z2) / (1.0 + a1_1 * z1)
        # 2nd order (Q=1):
        d = 1.0 + k + k * k
        a1_2 = 2.0 * (k * k - 1.0) / d
        a2_2 = (1.0 - k + k * k) / d
        H2 = (a2_2 + a1_2 * z1 + z2) / (1.0 + a1_2 * z1 + a2_2 * z2)
        return H1 * H2

    for f in (20, 40, 60, 80, 100, 120, 150, 200, 250):
        Hlp = eval_ir_freq(lp_st, f)
        Hm2 = eval_ir_freq(m2_st, f)
        rat = Hlp / Hm2
        ap_8k = ap3_freq(f, fc, 8000.0) * ap3_freq(f, fhi, 8000.0)
        ap_48k = ap3_freq(f, fc, 48000.0) * ap3_freq(f, fhi, 48000.0)
        e8 = rat / ap_8k
        e48 = rat / ap_48k
        print(f"  f={f:4d} Hz: |lp/m2|={20*math.log10(abs(rat)):+7.4f} dB | vs AP_8k: {20*math.log10(abs(e8)):+7.4f} dB ph={math.degrees(cmath.phase(e8)):+7.3f} | vs AP_48k: {20*math.log10(abs(e48)):+7.4f} dB ph={math.degrees(cmath.phase(e48)):+7.3f}")


if __name__ == "__main__":
    main()
