import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    sr = 48000

    print("=== 1. Separate g_in(0) and g_out(0) at sample k=0 using p3=4, fc=230, p5=4, p6=4! ===")
    # With p3=4, fc=230, y_lp[0] = 4.923e-8 * amp.
    # So amp = 1e7 => y_lp[0] = 0.4923! Compare m3[0] for ALC=0 vs ALC=1!
    for amp in (1e2, 1e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8):
        im = array.array("f", [0.0] * (32 * 2))
        im[0] = amp; im[1] = amp
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        y0 = 4.9225e-8 * amp
        print(f"  amp={amp:7.1e} (y_lp0={y0:8.4f}): m3_0[0]={m3_0[0]:.6e} m3_1[0]={m3_1[0]:.6e} rat={m3_1[0]/m3_0[0]:.7f}")

    print("\n=== 2. Check NLD=1 (|x|, homogeneous!) with ALC=1 across amp=1e-4..2.0 at t=1.0s and t=4.5s ===")
    L = 2 * sr
    for amp in (1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 2.0):
        s = array.array("f", [0.0] * (L * 2))
        for i in range(L):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        r0 = math.sqrt(sum(x * x for x in m3_0[80000:88000]) / 8000)
        r1_e = math.sqrt(sum(x * x for x in m3_1[8000:16000]) / 8000)
        r1_l = math.sqrt(sum(x * x for x in m3_1[80000:88000]) / 8000)
        print(f"  NLD=1 amp={amp:7.4f}: r1/r0 @0.2s={r1_e/r0:.6f} | @1.7s={r1_l/r0:.6f}")

    print("\n=== 3. Check exact ALC=1 block-size dependence (bs=6, 24, 48, 96, 512) on 60 Hz amp=0.5 ===")
    s_bs = array.array("f", [0.0] * (4800 * 2))
    for i in range(4800):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_bs[2 * i] = v; s_bs[2 * i + 1] = v
    ref48 = oracle.run_box("VirtBass", s_bs, block_size=48, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
    for bs in (6, 24, 96, 192, 384, 512):
        rb = oracle.run_box("VirtBass", s_bs, block_size=bs, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        c = oracle.compare_f32(ref48, rb)
        print(f"  ALC=1 bs={bs:3d} vs 48: exact={c['exact']} diffs={c['diffs']:4d} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    print("\n=== 4. Check NLD=1 step response (0.5 -> 0.05 at t=0.5s, 0.05 -> 0.5 at t=1.5s) to measure exact attack/hold/release! ===")
    # With NLD=1, m3_1 / m3_0 directly gives g_tot(t)!!
    L3 = 3 * sr
    s_st = array.array("f", [0.0] * (L3 * 2))
    for i in range(L3):
        t = i / sr
        amp = 0.5 if (t < 0.5 or t >= 2.0) else 0.05
        v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_st[2 * i] = v; s_st[2 * i + 1] = v
    m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", s_st, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)]), 2)[0]
    m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_st, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)]), 2)[0]
    for t_ms in (100, 450, 520, 550, 600, 700, 900, 1000, 1050, 1100, 1300, 1500, 1900, 2020, 2050, 2100, 2500, 2900):
        idx = int(t_ms * 48)
        r0 = math.sqrt(sum(x * x for x in m3_0[idx:idx + 800]) / 800)
        r1 = math.sqrt(sum(x * x for x in m3_1[idx:idx + 800]) / 800)
        print(f"  step t={t_ms:4d} ms: r0={r0:.6f} r1={r1:.6f} g_tot=r1/r0={r1/r0:.6f}")


if __name__ == "__main__":
    main()
