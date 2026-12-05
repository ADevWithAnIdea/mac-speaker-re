import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm
from explore33 import butt_lp_exact


def main():
    sr = 48000

    # 1. Measure EXACT attack at k = 0, 1, 2, 3, ... using NLD=1 (linear in gain!) with a tiny step at t=0
    #    Keep amp = 0.004 so env_out stays pinned at 0.05!
    #    Better yet: feed a 1-sample impulse at n=0 with amp = 2e5 (p3=4, fc=230, p5=4, p6=4, NLD=1)
    #    so y_lp[0] = 0.009845 > 0.001, and check m3_1[0] / m3_0[0] for amp = 1e4 .. 1e6!
    print("=== 1. NLD=1 at k=0 (p3=4, fc=230, p5=4, p6=4) for amp = 1e2 .. 1e8 ===")
    # With NLD=1, |g_in * x| = g_in * |x|, so m3_1[0] / m3_0[0] = g_in(0) * g_out(0) EXACTLY!
    for amp in (1e2, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 1e8):
        im = array.array("f", [0.0] * (32 * 2))
        im[0] = amp; im[1] = amp
        m0 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        m1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        y0 = 4.922502e-8 * amp
        print(f"  NLD=1 amp={amp:7.1e} (y0={y0:9.5f}): g_tot(0)={m1[0]/m0[0]:.8f}")

    # 2. Check NLD=3 at k=0 with fine sweep around y0 = 0.001 .. 1.0!
    print("\n=== 2. NLD=3 at k=0 fine sweep around y0 = 0.001 .. 1.0 ===")
    for amp in (1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 8e5, 1e6, 1.2e6, 1.5e6, 2e6, 5e6, 1e7):
        im = array.array("f", [0.0] * (32 * 2))
        im[0] = amp; im[1] = amp
        m0 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        m1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        y0 = 4.922502e-8 * amp
        # Compute m0_lin = 4.573100e-15 * amp
        # Note m1[0] / (1.16116e-7) = g_out(0) * tanh(0.8 * g_in(0) * y0)!
        print(f"  NLD=3 amp={amp:7.1e} (y0={y0:9.5f}): m1[0]={m1[0]:.7e} m1/m0={m1[0]/m0[0]:.7f}")

    # 3. Check EXACT attack of 2-pole envelope follower on NLD=1 (zero-lat) with DC step?
    #    Wait: NLD=1 on a 60Hz sine amp=0.004 gives exact env_in(k) at every sample!
    #    Let's test our candidate 2-stage ALC model against oracle on:
    #      (a) 60 Hz sine amp=0.5 (0..5s)
    #      (b) 60 Hz sine amp=0.004 (0..100ms)
    #      (c) tiny 1e-6 sine (0..4s)
    print("\n=== 3. Check exact 2-stage release with target = |x| (tiny 1e-6, zero-lat, NLD=1) ===")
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
    # Run exact simulation of stage1 + stage2 with x_8k = 1e-6 * sin(2*pi*60*k/8000)
    pk_off = max(range(4800, 5200), key=lambda i: abs(m0[i])) % 400
    for tau1, tau2, H in [(0.500, 0.500, 4000), (0.500, 0.500, 3999), (0.499, 0.499, 4000), (0.501, 0.501, 4000), (0.500, 0.498, 4000)]:
        a1 = math.exp(-1.0 / (8000.0 * tau1))
        a2 = math.exp(-1.0 / (8000.0 * tau2))
        s1 = 0.001; s2 = 0.001; h = H
        sim = [0.0] * 32000
        for k in range(32000):
            ax = abs(1e-6 * math.sin(2.0 * math.pi * 60.0 * k / 8000.0))
            if ax > s1:
                s1 = ax; h = H
            elif h > 0:
                h -= 1
            else:
                s1 = a1 * s1 + (1.0 - a1) * ax
            s2 = a2 * s2 + (1.0 - a2) * s1
            sim[k] = s2 / 0.001
        errs = []
        for n in range(24000 + pk_off, L4 - 400, 2400):
            r_meas = (m1[n] / m0[n]) / 0.4
            k8 = max(0, (n - 26) // 6)
            errs.append(r_meas - sim[k8])
        print(f"  tau1={tau1:.3f} tau2={tau2:.3f} H={H}: max_err={max(abs(e) for e in errs):.3e} | e[:4]={[round(e,6) for e in errs[:4]]} e[-3:]={[round(e,6) for e in errs[-3:]]}")


if __name__ == "__main__":
    main()
