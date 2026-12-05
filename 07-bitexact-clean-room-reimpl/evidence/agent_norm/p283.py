"""p283: Inspect EVERY 512-sample block around sd k=28..31 (b=224..248) & up k=173..176 (b=1384..1408)
and compare with p_fast(b*512) and p_fast 2 kHz ripple!"""
import array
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

def make_sine_seg(segs):
    tot = sum(n for n, _ in segs)
    x = array.array("f", [0.0] * (2 * tot))
    idx = 0
    for n, db in segs:
        amp = 10.0 ** (db / 20.0) if db > -200 else 0.0
        for _ in range(n):
            s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
            x[2 * idx] = s
            x[2 * idx + 1] = s
            idx += 1
    return x

x_sd = make_sine_seg([(40 * 4096, -14.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
Lr_sd = gain_L_by_block(ref_sd, x_sd, 512)
print("=== sd (-14 dBFS) EVERY b=222..242 ===")
for b in range(222, 243):
    print(f"  b={b:4d} (k={b/8:6.3f}, %24={(b*512)%24:2d}): L_ref={Lr_sd[b]:11.6f}")

# Also test sd with 1000 Hz vs 997 Hz vs 4000 Hz vs -14 dBFS starting at DIFFERENT initial p28 = -18.0, -18.1, -18.2, -18.3!
print("\n=== sd (-14 dBFS) steady lock level at k=38 across p28 = -18.0..-18.5 & freqs 1000/997/4000 Hz ===")
for freq in (1000.0, 997.0, 4000.0):
    amp = 10.0 ** (-14.0 / 20.0)
    xf = array.array("f", [0.0] * (2 * 40 * 4096))
    for i in range(40 * 4096):
        s = math.sin(2.0 * math.pi * freq * i / SR) * amp
        xf[2 * i] = s
        xf[2 * i + 1] = s
    for p28 in (-18.0, -18.05, -18.10, -18.20):
        rf = oracle.run_box("Norm", xf, 2, block_size=512, overrides=[("Norm", 28, p28)])
        Lf = gain_L_by_block(rf, xf, 512)
        print(f"  freq={freq:6.1f} p28={p28:6.2f}: L_lock(k=38)={Lf[38*8]:11.6f}  L(k=27)={Lf[27*8]:11.6f}  L(k=28)={Lf[28*8]:11.6f}  L(k=29)={Lf[29*8]:11.6f}  L(k=30)={Lf[30*8]:11.6f}")

# Also check up (-28 -> -22 dBFS) EVERY b=1382..1404!
x_up = make_sine_seg([(120 * 4096, -28.0), (65 * 4096, -22.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
Lr_up = gain_L_by_block(ref_up, x_up, 512)
print("\n=== up (-28 -> -22 dBFS) EVERY b=1382..1402 ===")
for b in range(1382, 1403):
    print(f"  b={b:4d} (k={b/8:6.3f}, %24={(b*512)%24:2d}): L_ref={Lr_up[b]:11.6f}")
