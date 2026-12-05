import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    sr = 48000

    # 1. Sample-by-sample release curve on tiny 1e-6 60 Hz sine (NLD=1) at peaks of m0!
    print("=== 1. Exact sample-by-sample release curve r[k_8k] at 8 kHz (tiny 1e-6, NLD=1) ===")
    L = 4 * sr
    s = array.array("f", [0.0] * (L * 2))
    for i in range(L):
        v = 1e-6 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
    m0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)]), 2)[0]
    m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)]), 2)[0]

    # Pick exact sample i where |m0[i]| is a local peak in each 60Hz half-period (every 400 samples = 8.333 ms)!
    # First find exact peak offset in [4800..5200]
    pk_off = max(range(4800, 5200), key=lambda i: abs(m0[i])) % 400
    print(f"  Peak sample offset mod 400 = {pk_off}")

    # Print around hold expiration (t = 480..540 ms, i.e., n = 23040..25920)
    print("  --- Around hold expiration (n = 23200..26000) ---")
    for n in range(23200 + pk_off, 26000, 400):
        r = (m1[n] / m0[n]) / 0.4
        print(f"    n={n:6d} (k_8k={n//6:5d}, t={n/48.0:7.3f} ms): r = {r:.9f}  1-r = {1.0-r:.3e}")

    # Collect clean samples from t = 500ms to 3900ms every 50ms (2400 samples = 6 half-periods)
    pts = []
    for n in range(24000 + pk_off, L - 400, 2400):
        r = (m1[n] / m0[n]) / 0.4
        pts.append((n / 48000.0, n // 6, r))

    # Print second differences / log-ratios at large t to get EXACT pole(s) of the release filter!
    print("  --- Clean release curve r(t) (every 200ms) ---")
    for t, k8, r in pts[::4]:
        print(f"    t={t:6.3f}s (k8={k8:5d}): r = {r:.9f}")

    # Fit exact discrete-time poles: check if r[k] satisfies r[k] = c1*r[k-1] + c2*r[k-2] (2nd-order AR!)
    # Use samples spaced by D = 400 at 8 kHz (50 ms = 2400 at 48 kHz)!
    # Solve r[m] = A*r[m-1] + B*r[m-2] on m = 5..60!
    s11 = s12 = s22 = b1 = b2 = 0.0
    for m in range(5, len(pts)):
        x1, x2, y = pts[m - 1][2], pts[m - 2][2], pts[m][2]
        s11 += x1 * x1; s12 += x1 * x2; s22 += x2 * x2
        b1 += x1 * y; b2 += x2 * y
    det = s11 * s22 - s12 * s12
    A = (s22 * b1 - s12 * b2) / det
    B = (-s12 * b1 + s11 * b2) / det
    # Characteristic roots of z^2 - A*z - B = 0 (for step dt = 0.05 s):
    disc = A * A + 4.0 * B
    print(f"\n  2nd-order AR fit (dt=50ms): A={A:.9f}, B={B:.9f}, disc={disc:+.9e}")
    if disc >= 0:
        z1 = 0.5 * (A + math.sqrt(disc))
        z2 = 0.5 * (A - math.sqrt(disc))
        tau1 = -0.05 / math.log(z1)
        tau2 = -0.05 / math.log(z2)
        print(f"    Real roots: z1={z1:.9f} (tau1={tau1*1000:.4f} ms), z2={z2:.9f} (tau2={tau2*1000:.4f} ms)")
    else:
        r_mag = math.sqrt(-B)
        ang = math.acos(A / (2.0 * r_mag))
        print(f"    Complex roots: |z|={r_mag:.9f}, ang={math.degrees(ang):.4f} deg")
    max_ar_err = max(abs(pts[m][2] - (A * pts[m - 1][2] + B * pts[m - 2][2])) for m in range(5, len(pts)))
    print(f"    max AR residual over 0.75..3.9s = {max_ar_err:.3e}")

    # 2. Measure EXACT ATTACK of env_in using NLD=1 with amp=0.004 (BELOW env_out floor, ABOVE env_in init!)
    print("\n=== 2. Exact ATTACK of env_in (NLD=1, amp=0.004 vs 0.002 vs 0.003) ===")
    # Use p3=4, fc=230, p5=4, p6=4 (ZERO latency!) and feed a 60 Hz sine amp=0.004!
    L_atk = 4800  # 100 ms
    for amp in (0.002, 0.004):
        sa = array.array("f", [0.0] * (L_atk * 2))
        for i in range(L_atk):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            sa[2 * i] = v; sa[2 * i + 1] = v
        ma0 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        ma1 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
        ]), 2)[0]
        print(f"  --- NLD=1 zero-lat amp={amp} ---")
        for ms in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80):
            idx = ms * 48
            # find max |ma0| in [idx:idx+48]
            j = max(range(idx, idx + 48), key=lambda k: abs(ma0[k]))
            print(f"    t={j/48.0:6.2f}ms (k8={j//6:3d}): ma0={ma0[j]:+.6e} ma1={ma1[j]:+.6e} g_tot={ma1[j]/ma0[j]:.7f}")

    # 3. Also check EXACT knee where env_in crosses F_in and env_out crosses F_out!
    # Sweep amp from 0.0005 to 0.020 on NLD=1 (stock params) at t = 0.2s (after attack settled, before hold expires!)
    print("\n=== 3. Fine sweep amp = 0.0005..0.020 on NLD=1 (stock) @ t=0.2s to find exact floors F_in and F_out! ===")
    L_s = 16000
    for amp in (0.0005, 0.0008, 0.0009, 0.00095, 0.0010, 0.0011, 0.002, 0.005, 0.007, 0.008, 0.0085, 0.009, 0.010, 0.015, 0.020):
        sa = array.array("f", [0.0] * (L_s * 2))
        for i in range(L_s):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            sa[2 * i] = v; sa[2 * i + 1] = v
        ma0 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 1.0)]), 2)[0]
        ma1 = oracle.deinterleave(oracle.run_box("VirtBass", sa, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 1.0)]), 2)[0]
        r0 = math.sqrt(sum(x * x for x in ma0[12000:16000]) / 4000)
        r1 = math.sqrt(sum(x * x for x in ma1[12000:16000]) / 4000)
        print(f"  amp={amp:8.5f}: g_tot={r1/r0:.7f} | g_tot/amp={(r1/r0)/amp:9.3f}")


if __name__ == "__main__":
    main()
