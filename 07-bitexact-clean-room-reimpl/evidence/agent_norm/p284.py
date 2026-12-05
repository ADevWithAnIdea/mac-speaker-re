"""p284: Measure EXACTLY what -15.342078 (sd 1kHz), -15.348869 (sd 997Hz), -12.075106 (sd 4kHz),
and -23.322328 (up 1kHz) equal! Check p_fast(k*4096), p_med, p_m_now, AND test sd with p28=-17..-21."""
import array
import ctypes
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_L_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(inv_curve_L(num / den) if den > 1e-14 else float("nan"))
    return out

# Compute exact steady-state BS.1770 + 80Hz HPF magnitude squared and 30ms p_fast min/mid/max for 1000, 997, 4000 Hz
def sc_mag2(freq):
    w = 2.0 * math.pi * freq / SR
    ej = complex(math.cos(-w), math.sin(-w))
    ej2 = ej * ej
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    H1 = (b1[0] + b1[1]*ej + b1[2]*ej2) / (a1[0] + a1[1]*ej + a1[2]*ej2)
    k = math.tan(math.pi * 80.0 / SR)
    n = 1.0 / (1.0 + math.sqrt(2.0)*k + k*k)
    b2 = [n, -2*n, n]
    a2 = [1.0, 2*(k*k-1)*n, (1 - math.sqrt(2.0)*k + k*k)*n]
    H2 = (b2[0] + b2[1]*ej + b2[2]*ej2) / (a2[0] + a2[1]*ej + a2[2]*ej2)
    return abs(H1 * H2) ** 2

for f, db in [(1000.0, -14.0), (997.0, -14.0), (4000.0, -14.0), (1000.0, -22.0)]:
    m2 = sc_mag2(f)
    # stereo power of sin(wt)*amp on both L and R = 2 * 0.5 * amp^2 * m2 = amp^2 * m2
    L_mean = db + 10.0 * math.log10(m2)
    # 2*f ripple through 30 ms 1-pole LPF: |H_pf(2f)| = (1 - a) / |1 - a * exp(-j 2pi 2f / SR)|
    a = math.exp(-1.0 / (SR * 0.030))
    w2 = 2.0 * math.pi * (2.0 * f) / SR
    Hpf = (1.0 - a) / abs(1.0 - a * complex(math.cos(-w2), math.sin(-w2)))
    rip_db = 10.0 * math.log10(1.0 + Hpf)
    print(f"f={f:6.1f} db={db:5.1f}: L_mean={L_mean:10.6f}, L_mean-2={L_mean-2:10.6f}, L_mean-0.691={L_mean-0.691:10.6f}, pf_rip=+/-{rip_db:.6f} dB")

# Test sd (-14 dBFS 1000 Hz) across WIDE p28 (-16, -17, -18, -19, -20, -22, -26) so it locks at DIFFERENT k!
print("\n=== sd (-14 dBFS 1000 Hz) lock level across p28 = -16..-26 (locks at different k!) ===")
amp = 10.0 ** (-14.0 / 20.0)
x14 = array.array("f", [0.0] * (2 * 80 * 4096))
for i in range(80 * 4096):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
    x14[2 * i] = s
    x14[2 * i + 1] = s

for p28 in (-16.0, -16.5, -17.0, -17.5, -18.0, -19.0, -20.0, -22.0, -26.0):
    rf = oracle.run_box("Norm", x14, 2, block_size=512, overrides=[("Norm", 28, p28)])
    Lf = gain_L_by_block(rf, x14, 512)
    # find first k where Lf stops changing (< 1e-5)
    k_lock = -1
    for k in range(10, 75):
        if abs(Lf[8*(k+1)] - Lf[8*k]) < 1e-5 and abs(Lf[8*k] - p28) > 0.05:
            k_lock = k
            break
    print(f"  p28={p28:6.2f}: k_lock={k_lock:3d} (k_lock%3={k_lock%3})  L_lock={Lf[8*75]:11.6f}  L(k_lock-1)={Lf[8*(k_lock-1)]:11.6f}")

# Also test sd (-14 dBFS) with 1000 Hz + PHASE SHIFT 0, 4, 8, 12, 16, 20 samples!
print("\n=== sd (-14 dBFS 1000 Hz, p28=-18) with initial phase shift phi = 0..20 samples ===")
for phi in (0, 4, 8, 12, 16, 20):
    xp = array.array("f", [0.0] * (2 * 40 * 4096))
    for i in range(40 * 4096):
        s = math.sin(2.0 * math.pi * 1000.0 * (i + phi) / SR) * amp
        xp[2 * i] = s
        xp[2 * i + 1] = s
    rf = oracle.run_box("Norm", xp, 2, block_size=512)
    Lf = gain_L_by_block(rf, xp, 512)
    print(f"  phi={phi:2d}: L_lock(k=38)={Lf[38*8]:11.6f}")
