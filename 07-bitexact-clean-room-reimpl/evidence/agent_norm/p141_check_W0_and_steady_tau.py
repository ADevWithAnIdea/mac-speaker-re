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
a34 = 10.0**(-34.0/20.0); P34 = 10.0**(-34.0/10.0)

# Test 1: Vary T_on = 10, 20, 40, 80, 120, 240, 400 blks of -14 (with p28=-14) -> then 120 blks of -34!
# Measure W_tot at dk = 25, 40, 60, 80, 100!
print("=== Test 1: -14 (T_on blks, p28=-14) -> -34 (120 blks): check W_tot(dk) vs T_on ===")
for Ton in [10, 20, 40, 80, 120, 240, 400]:
    x = make_segs([(Ton, a14), (120, a34)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    Ls = [get_L4k(x, yd, Ton + dk) for dk in range(120)]
    fo = [(10.0**(L/10.0) - P34) / (P14 - P34) for L in Ls]
    W = [0.0]*120
    for dk in range(1, 120):
        r = fo[dk] / fo[dk-1] if fo[dk-1] > 1e-6 else 1.0
        W[dk] = 1.0 / (1.0 - r) if 0 < r < 0.9999 else 0.0
    # Find dk where tau drops below 4.0 and where tau hits 2.05
    dk_4 = dk_2 = -1
    f_4 = f_2 = 0.0
    for dk in range(25, 118):
        dec = (W[dk] - 1.0) / W[dk-1] if W[dk-1] > 1.0 else 0.0
        tau = -dt / math.log(dec) if 0.01 < dec < 0.9999 else 0.0
        if dk_4 < 0 and 0.5 < tau < 4.0: dk_4 = dk; f_4 = 1 - fo[dk-1]
        if dk_2 < 0 and 0.5 < tau < 2.05: dk_2 = dk; f_2 = 1 - fo[dk-1]
    print(f"  Ton={Ton:3d}: L(25)={Ls[25]:7.3f} W(25)={W[25]:5.2f} W(40)={W[40]:5.2f} W(60)={W[60]:5.2f} W(100)={W[100]:5.2f} | tau<4@dk={dk_4:2d}(f={f_4:.3f}) tau<2.05@dk={dk_2:2d}(f={f_2:.3f})")

# Test 2: What about p28=-18 -> -14 (Ton blks) -> -34 (120 blks) for Ton = 120, 175, 185, 200, 300?!
# Remember p114 had the sharp drop at k=186 for p28=-18 -> -14!
print("\n=== Test 2: p28=-18 -> -14 (Ton blks) -> -34 (120 blks): check W_tot(dk) around k=186! ===")
for Ton in [120, 175, 185, 200, 300]:
    x = make_segs([(Ton, a14), (120, a34)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    Ls = [get_L4k(x, yd, Ton + dk) for dk in range(120)]
    fo = [(10.0**(L/10.0) - P34) / (P14 - P34) for L in Ls]
    W = [0.0]*120
    for dk in range(1, 120):
        r = fo[dk] / fo[dk-1] if fo[dk-1] > 1e-6 else 1.0
        W[dk] = 1.0 / (1.0 - r) if 0 < r < 0.9999 else 0.0
    print(f"  Ton={Ton:3d}: L(0)={Ls[0]:7.4f} L(25)={Ls[25]:7.3f} W(25)={W[25]:5.2f} W(40)={W[40]:5.2f} W(60)={W[60]:5.2f} W(100)={W[100]:5.2f}")
