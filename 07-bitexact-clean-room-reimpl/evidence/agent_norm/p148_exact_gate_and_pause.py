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
def get_L512(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-8]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs512(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 512
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*512):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*512
    return x

a14 = 10.0**(-14.0/20.0)

# Sec 1: Exact dk_unfreeze on -14 (120x4k) -> L2 (140x4k)!
print("=== Sec 1: Exact dk_unfreeze on -14 (120x4k) -> L2 (140x4k) ===")
for L2 in [-36, -40, -44, -48, -52, -56, -60, -64, -66, -68]:
    a2 = 10.0**(L2/20.0)
    x = make_segs512([(960, a14), (1120, a2)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    # Find FIRST dk >= 15 where L < -15.25!
    dk_u = -1; Lu = 0.0
    for dk in range(15, 138):
        L = get_L512(x, y, 960 + dk*8 + 7)
        if L is not None and L < -15.25:
            dk_u = dk; Lu = L
            break
    print(f"  L2={L2:3d} (dL={L2+14:3d}): dk_unfreeze={dk_u:3d} ({dk_u*4096/SR:6.3f}s)  L_at_unfreeze={Lu:8.4f}")

# Sec 2: Exact T_sil for -1.5 dB drop!
# Test A: Starting from t=0 silence (like stepped_pink): T_sil silence -> 20 blks of -42 dB (p28=-18)
a42 = 10.0**(-42.0/20.0)
print("\n=== Sec 2A: t=0 silence (T_sil blks) -> 20 blks of -42 dB (p28=-18) ===")
for Tsil in [10, 20, 30, 40, 46, 47, 48, 50, 60, 80, 94]:
    x = make_segs512([(Tsil, 0.0), (20, a42)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    drops = [(db, get_L512(x, y, Tsil + db)) for db in range(15) if get_L512(x, y, Tsil + db) is not None and get_L512(x, y, Tsil + db) < -18.5]
    first = drops[0] if drops else None
    print(f"  Tsil={Tsil:3d} ({Tsil*512/SR*1000:5.1f}ms): first_drop={first}")

# Test B: After steady -14 dB (200 blks of 512 = 2.13s) -> T_sil silence -> 20 blks of -42 dB (p28=-14)
print("\n=== Sec 2B: 200 blks of -14 -> T_sil silence -> 20 blks of -42 dB (p28=-14) ===")
for Tsil in [10, 16, 17, 18, 20, 30, 40, 50, 60, 80, 100]:
    x = make_segs512([(200, a14), (Tsil, 0.0), (20, a42)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 200 + Tsil
    L_pre = get_L512(x, y, 199)
    L_vals = [get_L512(x, y, b0 + db) for db in range(10)]
    drops = [(db, L) for db, L in enumerate(L_vals) if L is not None and L < L_pre - 1.0]
    first = drops[0] if drops else None
    print(f"  Tsil={Tsil:3d} ({Tsil*512/SR*1000:5.1f}ms): L_pre={L_pre:.3f}  first_drop={first}")
