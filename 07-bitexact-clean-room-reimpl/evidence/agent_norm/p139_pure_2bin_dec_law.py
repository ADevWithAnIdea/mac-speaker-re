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
c5 = 1.0 - math.exp(-dt / 5.0)
a34 = 10.0**(-34.0/20.0); P34 = 10.0**(-34.0/10.0)
a14 = 10.0**(-14.0/20.0); P14 = 10.0**(-14.0/10.0)

# Test 1: Pure 2-bin DOWN: p28=-14 -> immediate -34 (60 blks), default & VAD!
x = make_segs([(60, a34)])
yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld = [get_L4k(x, yd, k) for k in range(60)]
Lv = [get_L4k(x, yv, k) for k in range(60)]
Lvi = [Lv[0]] + [Lv[k-1] + (Lv[k] - Lv[k-1])/c5 for k in range(1, 60)]

def dump(name, Ls, P_old, P_new, k0=15, k1=50):
    print(f"\n=== {name} ===")
    print("  k   f_new(k-1)   r(k)     W_tot(k)   dec(k)    tau(k)   L_I(k)")
    fo = [(10.0**(L/10.0) - P_new) / (P_old - P_new) for L in Ls]
    W = [0.0]*len(Ls)
    for k in range(1, len(Ls)):
        r = fo[k] / fo[k-1] if abs(fo[k-1]) > 1e-6 else 1.0
        W[k] = 1.0 / (1.0 - r) if 0 < r < 0.9999 else 0.0
    for k in range(k0, k1):
        r = fo[k] / fo[k-1] if abs(fo[k-1]) > 1e-6 else 1.0
        dec = (W[k] - 1.0) / W[k-1] if W[k-1] > 1.0 else 0.0
        tau = -dt / math.log(dec) if 0.01 < dec < 0.9999 else 0.0
        print(f" {k:3d}    {1-fo[k-1]:8.5f}  {r:8.5f}   {W[k]:7.3f}   {dec:8.5f}  {tau:6.3f}s  {Ls[k]:8.4f}")

dump("PURE 2-BIN DOWN (p28=-14 -> -34) DEFAULT", Ld, P14, P34, 14, 46)
dump("PURE 2-BIN DOWN (p28=-14 -> -34) VAD inv", Lvi, P14, P34, 14, 46)

# Test 2: Pure 2-bin UP: p28=-22 -> immediate -14 (use X-ray -12 at each k? Wait: let's check k=14..100 with a12 X-ray?
# Even simpler: p28=-18 -> immediate -14, using X-ray -12 at k=15..60 for selected k, OR just check k=15..60!)
# Actually, let's check p28=-22 -> -14 at k = 15..55 (step 1) with 1-blk -12 X-ray! That's 40 quick runs (~2s)!
a12 = 10.0**(-12.0/20.0)
P22 = 10.0**(-22.0/10.0)
print("\n=== PURE 2-BIN UP (p28=-22 -> -14, X-ray -12) DEFAULT ===")
Lu = [0.0]*65
for k in range(14, 62):
    xu = make_segs([(k, a14), (1, a12)])
    yu = oracle.run_box("Norm", xu, 2, block_size=512, overrides=[("Norm", 28, -22.0)])
    Lu[k] = get_L4k(xu, yu, k)
dump("PURE 2-BIN UP (p28=-22 -> -14) DEFAULT", Lu, P22, P14, 16, 61)
