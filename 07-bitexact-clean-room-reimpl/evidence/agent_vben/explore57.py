import array
import math
import sys
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def run_mon(sig, mon, alc=0.0, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, float(mon)), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    N = 1800

    # 1. Check ALL-ZERO input!
    z = array.array("f", [0.0] * (N * 2))
    for mon, alc in ((1, 0), (1, 1), (2, 0), (3, 0), (3, 1)):
        o = run_mon(z, mon, alc)
        mx = max(abs(x) for x in o)
        print(f"Zero input (Mon={mon}, ALC={alc}): max|out| = {mx:.6e}, first nonzero = {next((i for i,x in enumerate(o) if x!=0), None)}")

    # 2. Check why Linearity ALC=0 (1e-4 vs 10*1e-5) was 78 dB!
    print("\n=== Linearity check across amps (60 Hz, NLD=1, ALC=0) ===")
    for a1, a2 in ((1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 1e-4), (1e-4, 1e-5)):
        s1 = array.array("f", [0.0] * (N * 2))
        s2 = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v1 = a1 * math.sin(2.0 * math.pi * 60.0 * i / sr)
            v2 = a2 * math.sin(2.0 * math.pi * 60.0 * i / sr)
            s1[2 * i] = v1; s1[2 * i + 1] = v1
            s2[2 * i] = v2; s2[2 * i + 1] = v2
        o1 = run_mon(s1, 3, 0)
        o2 = run_mon(s2, 3, 0)
        c = oracle.compare_f32(o1, array.array("f", [10.0 * x for x in o2]))
        print(f"  {a1:.0e} vs 10*{a2:.0e}: snr={c['snr_db']:.2f} dB, max_abs={c['max_abs']:.3e}")

    # 3. Shift invariance for d8 = 1..16 on BOTH ALC=0 and ALC=1!
    print("\n=== Shift invariance d8=1..16 (60 Hz amp=0.004, NLD=1): ALC=0 vs ALC=1 ===")
    s_base = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_base[2 * i] = v; s_base[2 * i + 1] = v
    m0_base = run_mon(s_base, 3, 0)
    m1_base = run_mon(s_base, 3, 1)
    for d8 in range(1, 17):
        d48 = 6 * d8
        s_sh = array.array("f", [0.0] * (N * 2))
        for i in range(d48, N):
            v = 0.004 * math.sin(2.0 * math.pi * 60.0 * (i - d48) / sr)
            s_sh[2 * i] = v; s_sh[2 * i + 1] = v
        m0_sh = run_mon(s_sh, 3, 0)
        m1_sh = run_mon(s_sh, 3, 1)
        c0 = oracle.compare_f32(m0_base[:N - d48], m0_sh[d48:])
        c1 = oracle.compare_f32(m1_base[:N - d48], m1_sh[d48:])
        print(f"  d8={d8:2d} (d48={d48:2d}): ALC=0 snr={c0['snr_db']:6.2f}dB (ulp={c0['max_ulp']:6d}) | ALC=1 snr={c1['snr_db']:6.2f}dB (ulp={c1['max_ulp']:7d})")


if __name__ == "__main__":
    main()
