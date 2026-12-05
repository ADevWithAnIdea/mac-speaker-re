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
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*4096):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
    return x

dt = 4096.0 / SR
a14 = 10.0**(-14.0/20.0); P14 = 10.0**(-14.0/10.0)

# Sec 1: Check small downward steps dL = 1.5, 2.0, 2.5, 3.0, 4.0 dB from -14 (120 blks) -> L2 (140 blks)!
# Wait: remember B2 holds at L2 + 0.6656, so for dL=2.0 (-16), B2 holds at -15.334!
# To read pure B3 on small steps without B2 interference, use p28=-14 -> -14(120) -> L2(120)
# and stop BEFORE L_I hits L2 + 0.6656 (at dk=88, f_old=0.227 -> L_I is 0.45..1.25 dB above L2!).
# For dL=3.0 (-17): B2 floor = -16.334, at dk=88 L_I = -16.12 > -16.334!
# Even better: use VAD mode (p45=5.0) where we invert L_hist cleanly? No, B2 is max(B1, B2, B3)!
# For dL=2.5 (-16.5): B2 floor = -15.834, at dk=80 L_I = -15.7 > -15.834!
print("=== Sec 1: Small downward steps -14 (120) -> L2 (120) ===")
for dL in [2.5, 3.0, 3.5, 4.0, 8.0, 20.0]:
    L2 = -14.0 - dL
    a2 = 10.0**(L2/20.0); P2 = 10.0**(L2/10.0)
    x = make_segs([(120, a14), (120, a2)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    Ls = [get_L4k(x, yd, 120 + dk) for dk in range(118)]
    fo = [(10.0**(L/10.0) - P2) / (P14 - P2) for L in Ls]
    W = [0.0]*118
    for dk in range(1, 118):
        r = fo[dk] / fo[dk-1] if fo[dk-1] > 1e-6 else 1.0
        W[dk] = 1.0 / (1.0 - r) if 0 < r < 0.9999 else 0.0
    row = f"  dL={dL:4.1f} (L2={L2:5.1f}): "
    for dk in [50, 65, 75, 82, 86, 88, 92, 100]:
        dec = (W[dk] - 1.0) / W[dk-1] if W[dk-1] > 1.0 else 0.0
        tau = -dt / math.log(dec) if 0.01 < dec < 0.9999 else 0.0
        row += f"dk{dk}:{tau:4.2f}s "
    print(row)

# Sec 2: TEST WHAT HAPPENS WHEN WE HAVE A 3-BIN HISTOGRAM!
# Run -14 (120 blks) -> -18 (30 blks) -> -34 (100 blks)  vs  -14 (120 blks) -> -14 (30 blks) -> -34 (100 blks)
# AND -14 (80) -> -16 (40) -> -34 (100)!
# This distinguishes CDF(L_I) vs CDF(L_I - delta) vs power-weighted CDF vs quantile!!
print("\n=== Sec 2: 3-bin test: -14 (80) -> L_mid (40) -> -34 (100) ===")
a34 = 10.0**(-34.0/20.0); P34 = 10.0**(-34.0/10.0)
for Lmid in [-14.0, -16.0, -18.0, -22.0, -34.0]:
    am = 10.0**(Lmid/20.0)
    x = make_segs([(80, a14), (40, am), (100, a34)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    Ls = [get_L4k(x, yd, 120 + dk) for dk in range(98)]
    row = f"  Lmid={Lmid:5.1f}: " + " ".join(f"dk{dk}:{Ls[dk]:7.3f}" for dk in [0, 20, 40, 60, 80, 95])
    print(row)
