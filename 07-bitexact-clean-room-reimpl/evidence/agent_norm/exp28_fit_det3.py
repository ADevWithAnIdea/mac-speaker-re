import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0
def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)
def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))
def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# Fit Det 3 on exp=-18, -24, -30 for amp=-12 dBFS (1 kHz L-only, stock)
# Wait: L_inf was -16.35236 for exp=-18, -16.34535 for exp=-24, -16.33263 for exp=-30!
# WAIT A SECOND! Why did L_inf differ slightly (-16.352 vs -16.345 vs -16.333) for exp=-18 vs -24 vs -30?!
# Let's check P(k) = (k * P_sig + M * P_0) / (k + M) on exp=-18 (k=12..25) and exp=-30 (k=20..36)!
a12 = 10.0 ** (-12.0 / 20.0)
n_5s = 512 * 400
x = array.array("f", [0.0]) * (2 * n_5s)
for i in range(n_5s): x[2*i] = a12 * math.sin(2*math.pi*1000*i/SR); x[2*i+1] = dc

for exp_v in [-18.0, -24.0, -30.0]:
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, exp_v)])
    # Extract L at b = 8*k for k = 10..40
    pts = []
    for k in range(10, 42):
        b = 8 * k
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        pts.append((k, L))
    # Fit L(k) = 10*log10(( (k-k0)*P_sig + M*P_init ) / (k - k0 + M)) + off
    # Actually just print P = 10^(L/10) and first/second diffs of 1/(P_sig - P) for candidate P_sig!
    P_end = 10.0 ** (pts[-1][1] / 10.0)
    print(f"\nexp={exp_v}: L_end={pts[-1][1]:+.6f} (P_end={P_end:.8f})")
    # Check if L(k) is linear in 1/(k + c) in dB OR in P!
    # Look at ratios dL(k+1)/dL(k) and dP(k+1)/dP(k)
    for idx in range(2, len(pts) - 1):
        k, L = pts[idx]
        dL = L - pts[idx-1][1]
        dLp = pts[idx-1][1] - pts[idx-2][1]
        if abs(dL) > 1e-4 and abs(dLp) > 1e-4:
            rL = dL / dLp
            # if dL ~ C / ((k+m)*(k+m-1)), then rL = (k+m-2)/(k+m) => k+m = 2/(1-rL)
            km_L = 2.0 / (1.0 - rL) if rL < 0.999 else 999
            P = 10**(L/10); Pp = 10**(pts[idx-1][1]/10); Ppp = 10**(pts[idx-2][1]/10)
            rP = (P - Pp) / (Pp - Ppp)
            km_P = 2.0 / (1.0 - rP) if rP < 0.999 else 999
            print(f"  k={k:2d}: L={L:+9.5f} dL={dL:+.6f} rL={rL:.5f}(k+m={km_L:5.2f}) | rP={rP:.5f}(k+m={km_P:5.2f})")
