import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def dft_1_3(buf, f0, sr=48000.0):
    L = len(buf)
    w1 = -2.0 * math.pi * f0 / sr
    w3 = -2.0 * math.pi * (3.0 * f0) / sr
    r1 = i1 = r3 = i3 = 0.0
    for n, x in enumerate(buf):
        r1 += x * math.cos(w1 * n); i1 += x * math.sin(w1 * n)
        r3 += x * math.cos(w3 * n); i3 += x * math.sin(w3 * n)
    return 2.0 * math.hypot(r1, i1) / L, 2.0 * math.hypot(r3, i3) / L


def main():
    print("=== 1. ALC=1 time evolution over 0..5.0 seconds on 60 Hz sine (amp=0.01, 0.1, 0.5, 1.0) ===")
    sr = 48000
    L = 5 * sr  # 5 seconds = 240,000 samples
    for amp in (0.01, 0.1, 0.5, 1.0):
        s = array.array("f", [0.0] * (L * 2))
        for i in range(L):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        print(f"  --- amp={amp} ---")
        for t_ms in (50, 100, 200, 500, 1000, 2000, 3000, 4000, 4800):
            idx = int(t_ms * 48)
            a1, a3 = dft_1_3(m3[idx:idx + 1600], 60.0)  # 2 periods = 1600 samp
            print(f"    t={t_ms:4d} ms: a1={a1:.7f} (a1/amp={a1/amp:.6f}) | a3={a3:.7f} (a3/amp={a3/amp:.6f}) | a3/a1={a3/max(1e-30,a1):.6f}")

    print("\n=== 2. ALC=1 frequency/waveform test (40 Hz vs 60 Hz vs 80 Hz vs 100 Hz, amp=0.5, at t=4.5s) ===")
    # Same input amplitude at 8 kHz (compensated by LR8_LP), check if ALC tracks PEAK, RMS, or mean(|x|)!
    for f0 in (40.0, 60.0, 80.0):
        L3 = 3 * sr
        s = array.array("f", [0.0] * (L3 * 2))
        for i in range(L3):
            v = 0.5 * math.sin(2.0 * math.pi * f0 * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        per = int(round(sr / f0))
        a_in, _ = dft_1_3(m2[L3 - 4 * per:L3], f0)
        a1, a3 = dft_1_3(m3[L3 - 4 * per:L3], f0)
        print(f"  f0={f0:5.1f} Hz: a_in(m2)={a_in:.6f} | a1={a1:.6f} | a3={a3:.6f} | a3/a1={a3/a1:.6f}")

    print("\n=== 3. ALC=1 on impulse at t=0: check exact ratio m3(ALC=1) / m3(ALC=0) for amp=1e-6, 1e-4, 1e-2, 0.1, 1.0! ===")
    N = 1024
    for amp in (1e-6, 1e-4, 1e-2, 0.1, 1.0):
        im = array.array("f", [0.0] * (N * 2))
        im[0] = amp; im[1] = amp
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        rats = [m3_1[i] / m3_0[i] for i in (12, 18, 24, 30, 60, 120, 240, 480) if abs(m3_0[i]) > 1e-35]
        print(f"  imp amp={amp:7.1e}: ratios at [12,18,24,30,60,120,240,480] = {[round(r, 7) for r in rats]}")

    print("\n=== 4. ALC=1 with NLD=1 (Full-Wave Rectifier |x|, NO saturation!) to directly see g_in * g_out! ===")
    # WHOA!! GENIUS IDEA!!
    # For NLD=1 (Full-Wave Rectifier |x|), |g_in * x| = g_in * |x|!!
    # So g_out * NLD_1(g_in * x) = (g_out * g_in) * |x| !!
    # If ALC is y = g_out * NLD(g_in * x) with g_out = 1/g_in, then for NLD=1 the output would be COMPLETELY INDEPENDENT OF ALC!!
    # Let's test ALC=0 vs ALC=1 with NLD=1 (Full-Wave Rectifier) and NLD=0 (Half-Wave Rectifier)!
    s60 = array.array("f", [0.0] * (48000 * 2))
    for i in range(48000):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s60[2 * i] = v; s60[2 * i + 1] = v
    for nld in (0, 1, 2, 3):
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, float(nld))]), 2)[0]
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, float(nld))]), 2)[0]
        r0 = math.sqrt(sum(x * x for x in m3_0[40000:48000]) / 8000)
        r1 = math.sqrt(sum(x * x for x in m3_1[40000:48000]) / 8000)
        print(f"  NLD={nld} (amp=0.5, t=0.83..1.0s): rms(ALC=0)={r0:.6f} rms(ALC=1)={r1:.6f} ratio={r1/r0:.6f}")


if __name__ == "__main__":
    main()
