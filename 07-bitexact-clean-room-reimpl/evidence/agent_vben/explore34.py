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


def dft_harmonics(sig, f0, sr=48000.0, n_harm=7):
    """Complex amplitude of k*f0 (k=1..n_harm) over an integer number of periods."""
    # Pick integer periods from second half of sig
    period = sr / f0  # e.g. 48000/60 = 800
    n_per = int((len(sig) // 2) // period)
    start = len(sig) - int(round(n_per * period))
    L = len(sig) - start
    res = {}
    for k in range(1, n_harm + 1):
        w = -2.0 * math.pi * (k * f0) / sr
        re = im = 0.0
        for n in range(L):
            x = sig[start + n]
            ang = w * (start + n)
            re += x * math.cos(ang)
            im += x * math.sin(ang)
        res[k] = complex(2.0 * re / L, 2.0 * im / L)
    return res


def main():
    print("=== 1. Monitor=3 (ALC=0) small-signal linearity -> isolates Wet Bandpass! ===")
    N = 4096
    # Use tiny mid impulse (1e-4) vs (2e-4) vs (1e-3) to check small-signal slope c1 of NLD!
    m3_by_amp = {}
    for amp in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        im = array.array("f", [0.0] * (N * 2))
        im[0] = amp; im[1] = amp
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)  # Monitor=3, ALC=0
        ]), 2)[0]
        m3_by_amp[amp] = m3
        pk = max(abs(x) for x in m3)
        print(f"  ALC=0 imp amp={amp:8.1e}: pk={pk:.6e}, pk/amp={pk/amp:.6e}, m3[12]/amp={m3[12]/amp:.6e}")

    # Compare scaled m3(1e-5) vs m3(1e-4) vs m3(1e-3)
    s1 = array.array("f", [x * 10.0 for x in m3_by_amp[1e-5]])
    print("  1e-5*10 vs 1e-4:", oracle.fmt_cmp("", oracle.compare_f32(m3_by_amp[1e-4], s1)))
    s2 = array.array("f", [x * 10.0 for x in m3_by_amp[1e-4]])
    print("  1e-4*10 vs 1e-3:", oracle.fmt_cmp("", oracle.compare_f32(m3_by_amp[1e-3], s2)))

    # Measure frequency response of small-signal Monitor=3 (ALC=0, amp=1e-4) divided by Monitor=2 (amp=1e-4)!
    print("\n=== 2. Small-signal H(Monitor=3, ALC=0) / H(Monitor=2) -> pure Wet Bandpass + NLD linear gain! ===")
    im_q = array.array("f", [0.0] * (N * 2))
    im_q[0] = 1e-4; im_q[1] = 1e-4
    m2_q = oracle.deinterleave(oracle.run_box("VirtBass", im_q, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    m3_q = m3_by_amp[1e-4]

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    def butt_section_freq(f, f0, order, hp, sr):
        k = math.tan(math.pi * f0 / sr)
        z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
        z2 = z1 * z1
        H = 1.0 + 0j
        for j in range(order // 2):
            d = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order))
            k2 = k * k
            norm = 1.0 / (1.0 + d * k + k2)
            a1 = 2.0 * (k2 - 1.0) * norm
            a2 = (1.0 - d * k + k2) * norm
            if hp:
                b0 = norm
                H *= (b0 - 2.0 * b0 * z1 + b0 * z2) / (1.0 + a1 * z1 + a2 * z2)
            else:
                b0 = k2 * norm
                H *= (b0 + 2.0 * b0 * z1 + b0 * z2) / (1.0 + a1 * z1 + a2 * z2)
        if order % 2 == 1:
            norm = 1.0 / (1.0 + k)
            a1 = (k - 1.0) * norm
            if hp:
                b0 = norm
                H *= (b0 - b0 * z1) / (1.0 + a1 * z1)
            else:
                b0 = k * norm
                H *= (b0 + b0 * z1) / (1.0 + a1 * z1)
        return H

    for f in (40, 60, 80, 100, 119.6532, 150, 200, 250, 300, 374.9813, 500, 700, 1000):
        Hm3 = eval_ir_freq(m3_q, f)
        Hm2 = eval_ir_freq(m2_q, f)
        rat = Hm3 / Hm2
        # Compare against LR6_HP(fc, 8k) * LR6_LP(fhi, 8k) * z_8k^(-2)!
        z8 = cmath.exp(-1j * 2.0 * math.pi * f / 8000.0)
        bp8 = (butt_section_freq(f, fc, 3, True, 8000.0) ** 2) * (butt_section_freq(f, fhi, 3, False, 8000.0) ** 2) * (z8 ** 2)
        err = rat / bp8
        print(f"  f={f:8.2f} Hz: |m3/m2|={20*math.log10(max(1e-30,abs(rat))):+8.3f} dB | vs LR6_BP_8k*z^-2: |err|={abs(err):.6f} ({20*math.log10(max(1e-30,abs(err))):+7.3f} dB) ph={math.degrees(cmath.phase(err)):+7.2f} deg")

    print("\n=== 3. Harmonic sweep at 60 Hz with ALC=0 (NLD Type=3) across amplitudes 0.01..4.0! ===")
    M = 8000  # 10 periods of 60 Hz (800 samp/period)
    for amp in (0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 4.0):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
            s[2 * i] = v; s[2 * i + 1] = v
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)
        ]), 2)[0]
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 2.0)
        ]), 2)[0]
        h2 = dft_harmonics(m2, 60.0, n_harm=1)
        h3 = dft_harmonics(m3, 60.0, n_harm=7)
        a_in = abs(h2[1])
        # Divide h3[k] by bp8(k*60) to get raw NLD harmonic amplitudes BEFORE bandpass!
        raw = {}
        for k in (1, 2, 3, 5, 7):
            fk = k * 60.0
            z8 = cmath.exp(-1j * 2.0 * math.pi * fk / 8000.0)
            bp8 = (butt_section_freq(fk, fc, 3, True, 8000.0) ** 2) * (butt_section_freq(fk, fhi, 3, False, 8000.0) ** 2) * (z8 ** 2)
            # Also account for H_AI(fk) vs H_AI(60)? Wait: m2 ALREADY has H_AI(60), m3 has H_AI(k*60)!
            raw[k] = abs(h3[k]) / abs(bp8)
        print(f"  amp={amp:5.2f} (in60={a_in:.5f}): raw 1f={raw[1]:.6f} ({raw[1]/a_in:.5f}*in) | 2f={raw[2]:.2e} | 3f={raw[3]:.6f} (3f/1f={raw[3]/raw[1]:.5f}) | 5f={raw[5]:.6f} (5f/1f={raw[5]/raw[1]:.5f}) | 7f={raw[7]:.6f}")

    print("\n=== 4. Same 60 Hz sweep with ALC=1 (STOCK!) across amplitudes 0.001..2.0! ===")
    for amp in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 2.0):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
            s[2 * i] = v; s[2 * i + 1] = v
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)
        ]), 2)[0]
        h3 = dft_harmonics(m3, 60.0, n_harm=5)
        r31 = abs(h3[3]) / max(1e-30, abs(h3[1]))
        r51 = abs(h3[5]) / max(1e-30, abs(h3[1]))
        print(f"  ALC=1 amp={amp:6.3f}: |1f|/amp={abs(h3[1])/amp:.6f} | |3f|/amp={abs(h3[3])/amp:.6f} | 3f/1f={r31:.6f} | 5f/1f={r51:.6f}")


if __name__ == "__main__":
    main()
