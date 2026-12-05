"""p292: Measure EXACT steady-state W_hi and tau(R) by varying T_on = 60, 120, 180, 240 blocks of -14 -> -28 dBFS (p28=-14)!"""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DT4K = 4096.0 / SR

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

a14 = 10.0 ** (-14.0 / 20.0)
a28 = 10.0 ** (-28.0 / 20.0)

print("=== 1. Vary T_on = 60, 120, 180, 240 blocks of -14 dBFS (p28=-14) -> -28 dBFS ===")
for n_on in (60, 120, 180, 240):
    n1 = n_on * 4096
    n2 = 120 * 4096
    x = array.array("f", [0.0] * (2 * (n1 + n2)))
    for i in range(n1 + n2):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a28)
        x[2 * i] = s
        x[2 * i + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    L = gain_L_by_block(ref, x, 512)
    # Print L at dk = 10, 20, 22, 24, 30, 40, 60, 80, 100 after n_on!
    pts = [(dk, L[8*(n_on+dk)]) for dk in (0, 15, 22, 25, 30, 40, 60, 80, 100)]
    print(f"  n_on={n_on:3d}: " + "  ".join(f"dk={dk}:{v:8.4f}" for dk, v in pts))

# Now print EVERY k from n_on+18 to n_on+118 for n_on=240 (100% steady state!), AND compute implied W_eff(dk) and tau(dk)!
print("\n=== 2. Steady-state n_on=240 (-14 -> -28 dBFS): exact slope dL/dk & 2-bin inversion ===")
n_on = 240
n1 = n_on * 4096
n2 = 150 * 4096
x = array.array("f", [0.0] * (2 * (n1 + n2)))
for i in range(n1 + n2):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a28)
    x[2 * i] = s
    x[2 * i + 1] = s
ref = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
L = gain_L_by_block(ref, x, 512)

# For a pure 2-bin histogram with power ratio r_p = p_lo / p_hi = 10^(-14/10) = 0.0398107:
# At any k after transition (dk >= 16):
#   L(k) = L_hi + 10*log10((W_hi + W_lo * r_p) / (W_hi + W_lo))
# Let u(k) = W_lo(k) / W_hi(k) = R(k) (exact! Because all bins > b_I are hi and all bins < b_I are lo!)
# Wait: (1 + u * r_p) / (1 + u) = P_ref / P_hi = q(k)
# => u(k) = (1 - q(k)) / (q(k) - r_p) !!
# AND between k and k+1:
#   W_hi(k+1) = dec(k) * W_hi(k)
#   W_lo(k+1) = dec(k) * W_lo(k) + 1
# => u(k+1) = u(k) + 1 / (dec(k) * W_hi(k))
# => du(k) = u(k+1) - u(k) = 1 / W_hi(k+1)!!
# THEREFORE:
#   W_hi(k+1) = 1 / (u(k+1) - u(k))  <-- DIRECTLY MEASURES W_hi(k) AT EVERY SINGLE STEP WITHOUT ANY MODEL!!
#   dec(k) = W_hi(k+1) / W_hi(k) = du(k-1) / du(k)  <-- DIRECTLY MEASURES dec(k) AND tau(k) MODEL-FREE!!
L_hi = -14.0
r_p = 10.0 ** (-14.0 / 10.0)
us = {}
for dk in range(18, 145):
    q = 10.0 ** ((L[8*(n_on + dk)] - L_hi) / 10.0)
    if q > r_p + 1e-6:
        us[dk] = (1.0 - q) / (q - r_p)

print(f"  {'dk':>4s} {'L_ref':>9s} {'R=u(dk)':>9s} {'cdf':>7s} {'W_hi=1/du':>10s} {'dec=du-/du':>10s} {'tau_obs':>8s}")
for dk in range(24, 130):
    if dk-1 in us and dk in us and dk+1 in us:
        du_prev = us[dk] - us[dk - 1]
        du_curr = us[dk + 1] - us[dk]
        W_hi = 1.0 / du_curr
        dec = du_prev / du_curr
        tau_obs = -DT4K / math.log(dec) if 0.5 < dec < 0.99999 else float("nan")
        R = us[dk]
        cdf = R / (1.0 + R)
        if dk % 2 == 0 or (1.0 <= R <= 4.0):
            print(f"  {dk:4d} {L[8*(n_on+dk)]:9.5f} {R:9.5f} {cdf:7.4f} {W_hi:10.4f} {dec:10.6f} {tau_obs:8.4f}")
