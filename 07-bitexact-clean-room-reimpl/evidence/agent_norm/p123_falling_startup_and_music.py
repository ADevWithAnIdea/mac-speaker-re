import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L4k(x, y, k):
    s1 = (k + 1) * 4096
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

print("=== 1. PURE FALLING STARTUP: p28=-18 -> const -30, -35, -40 dBFS (k=10..120) ===")
N = 130 * 4096
for lvl in [-24.0, -30.0, -35.0, -40.0]:
    a = 10.0**(lvl/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"\n  p28=-18 -> const {lvl:.0f} dBFS:")
    P18 = 10.0**(-18.0/10.0); Pnew = 10.0**(lvl/10.0)
    for k in [10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40, 50, 60, 80, 100, 120]:
        L = get_L4k(x, y, k)
        Lp = get_L4k(x, y, k-1)
        P = 10.0**(L/10.0)
        wn_wo = (P18 - P) / (P - Pnew) if (P18 > P > Pnew + 1e-9) else 0.0
        # Also check B2 theoretical level at k: starts at b=47 (k=5.875), tau=2.3157s toward lvl+0.678
        t_b2 = max(0.0, (k*8 - 47) * 512.0 / SR)
        Lb2 = (lvl + 0.678) + (-18.0 - (lvl + 0.678)) * math.exp(-t_b2 / 2.3157)
        who = "B3!" if L > Lb2 + 0.05 else "B1/B2"
        print(f"    k={k:3d} ({k*4096/SR:5.2f}s): L={L:9.5f} (dL={L-Lp:+.5f})  Lb2={Lb2:7.3f} [{who:5s}]  W_new/W_old={wn_wo:8.4f}")
