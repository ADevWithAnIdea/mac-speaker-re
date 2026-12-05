import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    sr = 48000

    print("=== 1. Resolve NLD=3 (0.1523) vs NLD=1 (0.05) at amp=0.005 with p4=200, 375, 500! ===")
    L = 24000  # 0.5 s
    s = array.array("f", [0.0] * (L * 2))
    for i in range(L):
        v = 0.005 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
    for nld in (0, 1, 2, 3, 5):
        for p4 in (200.0, 374.98126220703125, 500.0):
            m0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 4, p4), ("VirtBass", 9, float(nld))
            ]), 2)[0]
            m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 4, p4), ("VirtBass", 9, float(nld))
            ]), 2)[0]
            r0 = math.sqrt(sum(x * x for x in m0[16000:24000]) / 8000)
            r1 = math.sqrt(sum(x * x for x in m1[16000:24000]) / 8000)
            pk0 = max(abs(x) for x in m0[16000:24000])
            pk1 = max(abs(x) for x in m1[16000:24000])
            print(f"  NLD={nld} p4={p4:6.1f}: r0={r0:.7f} r1={r1:.7f} r1/r0={r1/r0:.6f} | pk0={pk0:.7f} pk1={pk1:.7f}")

    print("\n=== 2. Check NLD=3 amp sweep 0.0001..0.05 at t=0.2s (BEFORE 500ms hold expires!) ===")
    L_s = 16000
    for amp in (0.0001, 0.0005, 0.0009, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.10):
        sa = array.array("f", [0.0] * (L_s * 2))
        for i in range(L_s):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            sa[2 * i] = v; sa[2 * i + 1] = v
        m0 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 3.0)]), 2)[0]
        m1 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)]), 2)[0]
        # DFT 1f and 3f on [12000:16000] (5 periods)
        def dft_1_3(buf):
            w1 = -2.0 * math.pi * 60.0 / sr
            w3 = -2.0 * math.pi * 180.0 / sr
            r1 = sum(buf[n] * math.cos(w1 * n) for n in range(len(buf)))
            i1 = sum(buf[n] * math.sin(w1 * n) for n in range(len(buf)))
            r3 = sum(buf[n] * math.cos(w3 * n) for n in range(len(buf)))
            i3 = sum(buf[n] * math.sin(w3 * n) for n in range(len(buf)))
            return 2.0 * math.hypot(r1, i1) / len(buf), 2.0 * math.hypot(r3, i3) / len(buf)
        a1_0, a3_0 = dft_1_3(m0[12000:16000])
        a1_1, a3_1 = dft_1_3(m1[12000:16000])
        print(f"  NLD=3 amp={amp:7.4f}: a1_1/a1_0={a1_1/a1_0:.6f} | a3_1/a1_1={a3_1/a1_1:.6f}")

    print("\n=== 3. Exact release test: compare clean r(t) from explore42 against 2-stage 1-pole(tau=500ms) ===")
    # Re-probe clean release at 100ms steps with zero-lat (p3=4, fc=230, p5=4, p6=4, NLD=1) so BP delay is minimal!
    L4 = 4 * sr
    st = array.array("f", [0.0] * (L4 * 2))
    for i in range(L4):
        v = 1e-6 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        st[2 * i] = v; st[2 * i + 1] = v
    m0 = oracle.deinterleave(oracle.run_box("VirtBass", st, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    m1 = oracle.deinterleave(oracle.run_box("VirtBass", st, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    pk_off = max(range(4800, 5200), key=lambda i: abs(m0[i])) % 400
    print("  Checking exact hold expiration sample (zero-lat p3=4,p5=4,p6=4):")
    for n in range(23600 + pk_off, 25600, 400):
        r = (m1[n] / m0[n]) / 0.4
        print(f"    n={n:6d} (k8={n//6:5d}, t={n/48.0:7.3f}ms): r={r:.9f} (1-r={1-r:.3e})")
    # Simulate 2 cascaded 1-poles with alpha = exp(-1/(8000*tau)) after hold H samples!
    # Check tau = 0.500s (and 0.495..0.505s) at t = 0.5..3.9s!
    for tau in (0.490, 0.495, 0.500, 0.505):
        alpha = math.exp(-1.0 / (8000.0 * tau))
        s1 = 1.0; s2 = 1.0
        max_e = 0.0
        for k8 in range(32000):
            if k8 >= 4000:  # 500ms hold at 8kHz
                s1 = alpha * s1
                s2 = alpha * s2 + (1.0 - alpha) * s1
            n = k8 * 6
            if n >= 24000 and (n % 400) == pk_off and n < L4 - 400:
                # wait: m1 is delayed by ~26 samples (ell7 group delay = ~4.3 samples at 8kHz)
                pass
        # Just compare at sampled points with delay lag!
        vals_sim = [1.0] * 32000
        s1 = s2 = 1.0
        for k8 in range(32000):
            if k8 >= 4000:
                s1 = alpha * s1
                s2 = alpha * s2 + (1.0 - alpha) * s1
            vals_sim[k8] = s2
        errs = []
        for n in range(24000 + pk_off, L4 - 400, 2400):
            r_meas = (m1[n] / m0[n]) / 0.4
            k8 = max(0, (n - 26) // 6)
            errs.append(r_meas - vals_sim[k8])
        print(f"  2-pole tau={tau:.3f}s (lag=26): max_abs_err={max(abs(e) for e in errs):.3e} | errs[:5]={[round(e,6) for e in errs[:5]]} errs[-3:]={[round(e,6) for e in errs[-3:]]}")


if __name__ == "__main__":
    main()
