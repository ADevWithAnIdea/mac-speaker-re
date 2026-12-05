import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def dft_1_3(buf, f0=60.0, sr=48000.0):
    L = len(buf)
    w1 = -2.0 * math.pi * f0 / sr
    w3 = -2.0 * math.pi * (3.0 * f0) / sr
    r1 = i1 = r3 = i3 = 0.0
    for n, x in enumerate(buf):
        r1 += x * math.cos(w1 * n); i1 += x * math.sin(w1 * n)
        r3 += x * math.cos(w3 * n); i3 += x * math.sin(w3 * n)
    return 2.0 * math.hypot(r1, i1) / L, 2.0 * math.hypot(r3, i3) / L


def main():
    sr = 48000

    print("=== 1. Fine time trace (every 50ms from 0..1500ms) on 60 Hz amp=0.5 (ALC=1) ===")
    L = 2 * sr
    s = array.array("f", [0.0] * (L * 2))
    for i in range(L):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
    m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)
    ]), 2)[0]
    for t_ms in (0, 20, 40, 100, 200, 300, 400, 450, 500, 520, 550, 600, 700, 800, 1000, 1200, 1500, 1900):
        idx = int(t_ms * 48)
        a1, a3 = dft_1_3(m3[idx:idx + 800])  # 1 period = 800 samp = 16.67 ms
        print(f"  t={t_ms:4d} ms: a1={a1:.7f} a3={a3:.7f} a3/a1={a3/max(1e-30,a1):.5f}")

    print("\n=== 2. Does ALC depend on BP_Upper_Freq (p4) or HarmGain (p7)? (Feedforward vs Feedback test!) ===")
    # Check 60 Hz amp=0.5 at t=0.1s and t=1.9s with p4=375 vs p4=200 vs p4=500, and p7=0 vs p7=-6!
    for label, ov in [
        ("base (p4=375, p7=0)", []),
        ("p4=200 Hz",           [("VirtBass", 4, 200.0)]),
        ("p4=500 Hz",           [("VirtBass", 4, 500.0)]),
        ("p7=-6 dB",            [("VirtBass", 7, -6.0)]),
    ]:
        m = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)
        ] + ov), 2)[0]
        a1_early, a3_early = dft_1_3(m[4800:5600])
        a1_late, a3_late = dft_1_3(m[88000:88800])
        print(f"  {label:22s}: @100ms a1={a1_early:.6f} a3={a3_early:.6f} | @1833ms a1={a1_late:.6f} a3={a3_late:.6f} | late/early={a1_late/a1_early:.5f}")

    print("\n=== 3. Check ALL 4 NLDs (0, 1, 2, 3) at t = 4.8s (settled!) ===")
    L5 = 5 * sr
    s5 = array.array("f", [0.0] * (L5 * 2))
    for i in range(L5):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s5[2 * i] = v; s5[2 * i + 1] = v
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s5[:48000 * 2], block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    rms_in = math.sqrt(sum(x * x for x in m2_5[40000:48000]) / 8000)
    print(f"  Input m2 RMS = {rms_in:.6f}")
    for nld in (0, 1, 2, 3):
        m = oracle.deinterleave(oracle.run_box("VirtBass", s5, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, float(nld))
        ]), 2)[0]
        r_early = math.sqrt(sum(x * x for x in m[4800:12800]) / 8000)
        r_mid = math.sqrt(sum(x * x for x in m[48000:56000]) / 8000)
        r_late = math.sqrt(sum(x * x for x in m[224000:232000]) / 8000)
        print(f"  NLD={nld}: rms@0.1s={r_early:.6f} rms@1.0s={r_mid:.6f} rms@4.7s={r_late:.6f} (late/in={r_late/rms_in:.5f})")

    print("\n=== 4. Check impulse amp=1e-6 at t=0..1.0s (does 0.400000 stay constant?) ===")
    # Use a tiny 60 Hz sine (amp=1e-5) starting at t=0 -> check a1/a1(ALC=0) from t=0 to 1.0s!
    s_tiny = array.array("f", [0.0] * (48000 * 2))
    for i in range(48000):
        v = 1e-5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_tiny[2 * i] = v; s_tiny[2 * i + 1] = v
    m3_t0 = oracle.deinterleave(oracle.run_box("VirtBass", s_tiny, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    m3_t1 = oracle.deinterleave(oracle.run_box("VirtBass", s_tiny, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
    for t_ms in (20, 50, 100, 200, 500, 800):
        idx = int(t_ms * 48)
        a0, _ = dft_1_3(m3_t0[idx:idx + 800])
        a1, _ = dft_1_3(m3_t1[idx:idx + 800])
        print(f"  tiny 1e-5 t={t_ms:4d} ms: a1(ALC=1)/a1(ALC=0) = {a1/a0:.7f}")


if __name__ == "__main__":
    main()
