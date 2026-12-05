import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    sr = 48000

    print("=== 1. Fit exact release curve r(t) = g_tot(t) / 0.4 on tiny 1e-6 60 Hz sine (NLD=1) ===")
    L = 4 * sr
    s = array.array("f", [0.0] * (L * 2))
    for i in range(L):
        v = 1e-6 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
    m0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)]), 2)[0]
    m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)]), 2)[0]

    # Sample r(t) = rms(m1)/rms(m0) / 0.4 at clean points
    pts = []
    for t_ms in (100, 400, 470, 480, 490, 500, 510, 520, 540, 560, 600, 650, 700, 800, 900, 1000, 1200, 1500, 1800, 2200, 2600, 3000, 3500, 3900):
        idx = int(t_ms * 48)
        r0 = math.sqrt(sum(x * x for x in m0[idx:idx + 800]) / 800)
        r1 = math.sqrt(sum(x * x for x in m1[idx:idx + 800]) / 800)
        val = (r1 / r0) / 0.4
        pts.append((t_ms / 1000.0, val))
        print(f"  t={t_ms:4d} ms: r(t) = {val:.8f}   ln(r)={math.log(max(1e-30,val)):+.6f}")

    # Fit 2-pole release: r(t) = (tau1*exp(-dt/tau1) - tau2*exp(-dt/tau2)) / (tau1 - tau2) for dt = t - t_hold!
    print("\n=== 2. Fit 2-pole (hold + 2 cascaded 1-poles) to r(t) ===")
    def eval_2pole(t, t_hold, tau1, tau2):
        dt = t - t_hold
        if dt <= 0:
            return 1.0
        if abs(tau1 - tau2) < 1e-6:
            return (1.0 + dt / tau1) * math.exp(-dt / tau1)
        return (tau1 * math.exp(-dt / tau1) - tau2 * math.exp(-dt / tau2)) / (tau1 - tau2)

    # Also test 3-pole and 1-pole-of-linear and exact hold time t_hold!
    best = (1e9, None)
    for t_hold_ms in range(475, 515, 5):
        th = t_hold_ms / 1000.0
        for t1_ms in range(300, 900, 20):
            for t2_ms in range(50, 700, 20):
                t1, t2 = t1_ms / 1000.0, t2_ms / 1000.0
                err = max(abs(eval_2pole(t, th, t1, t2) - v) for t, v in pts)
                if err < best[0]:
                    best = (err, (th, t1, t2))
    print(f"  Coarse 2-pole fit: max_err={best[0]:.6e}, t_hold={best[1][0]*1000:.1f}ms, tau1={best[1][1]*1000:.1f}ms, tau2={best[1][2]*1000:.1f}ms")
    # Refine!
    th0, t10, t20 = best[1]
    for step in (0.01, 0.002, 0.0005):
        for dth in (-2, -1, 0, 1, 2):
            for dt1 in (-2, -1, 0, 1, 2):
                for dt2 in (-2, -1, 0, 1, 2):
                    th, t1, t2 = th0 + dth * step, t10 + dt1 * step, t20 + dt2 * step
                    if t1 <= 0.01 or t2 <= 0.01: continue
                    err = max(abs(eval_2pole(t, th, t1, t2) - v) for t, v in pts)
                    if err < best[0]:
                        best = (err, (th, t1, t2))
        th0, t10, t20 = best[1]
    print(f"  Refined 2-pole fit: max_err={best[0]:.6e}, t_hold={th0*1000:.3f}ms, tau1={t10*1000:.3f}ms, tau2={t20*1000:.3f}ms")
    for t, v in pts:
        p = eval_2pole(t, th0, t10, t20)
        if t >= 0.47:
            print(f"    t={t*1000:5.0f}ms: meas={v:.7f} pred={p:.7f} diff={v-p:+.2e}")

    print("\n=== 3. Check exact k=0 impulse with p5=2, p6=2 (w_bp[0]=0, w_bp[1]=0) vs p5=4, p6=4! ===")
    # With p5=2, p6=2, Wet_BP has 2 samples delay at 8kHz, so env_out sees ZERO at k=0,1!
    for amp in (1e2, 1e6, 1e7, 1e8):
        im = array.array("f", [0.0] * (32 * 2))
        im[0] = amp; im[1] = amp
        m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        y0 = 4.9225e-8 * amp
        print(f"  p5=2,p6=2 amp={amp:7.1e} (y_lp0={y0:8.4f}): m3_0[12]={m3_0[12]:+.6e} m3_1[12]={m3_1[12]:+.6e} rat={m3_1[12]/m3_0[12]:.7f}")

    print("\n=== 4. Measure EXACT attack time constant on NLD=1 with sudden 0 -> 0.5 step (60 Hz sine)! ===")
    # Start with 1s of 1e-6 (or 0), then jump to 0.5 at t = 0!
    # Wait: even simpler, start at t=0 with 60 Hz amp=0.5 on NLD=1, inspect sample-by-sample m1/m0 at k_8k = 0..200!
    L1 = 4800  # 100 ms
    s_atk = array.array("f", [0.0] * (L1 * 2))
    for i in range(L1):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_atk[2 * i] = v; s_atk[2 * i + 1] = v
    ma0 = oracle.deinterleave(oracle.run_box("VirtBass", s_atk, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)]), 2)[0]
    ma1 = oracle.deinterleave(oracle.run_box("VirtBass", s_atk, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)]), 2)[0]
    for ms in (2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 90):
        idx = ms * 48
        r0 = math.sqrt(sum(x * x for x in ma0[idx:idx + 96]) / 96)
        r1 = math.sqrt(sum(x * x for x in ma1[idx:idx + 96]) / 96)
        print(f"  NLD=1 attack t={ms:3d} ms: r0={r0:.6f} r1={r1:.6f} g_tot={r1/max(1e-30,r0):.6f}")


if __name__ == "__main__":
    main()
