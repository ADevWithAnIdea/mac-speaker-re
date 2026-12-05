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

# Sec 1: Exact relative/absolute gate in Branch 3!
# -14 (120*8 = 960 blks of 512) -> L2 (100*8 = 800 blks of 512), p28 = -14.0
print("=== Sec 1: Branch 3 gate test: -14 (120x4k) -> L2 (100x4k) ===")
for L2 in [-24, -34, -44, -54, -60, -64, -68, -70, -72]:
    a2 = 10.0**(L2/20.0)
    x = make_segs512([(960, a14), (800, a2)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    # Read at dk = 0, 20, 40, 60, 80, 95 (in 4k blocks -> b = 960 + dk*8 + 7)
    vals = [get_L512(x, y, 960 + dk*8 + 7) for dk in [0, 30, 60, 80, 95]]
    print(f"  L2={L2:3d} dBFS: " + "  ".join(f"dk{dk}:{v:8.4f}" for dk, v in zip([0,30,60,80,95], vals)))

# Sec 2: Exact sil_cnt and act_cnt for -1.5 dB pause-to-quiet drop!
# Start with p28 = -18.0, 20 blks of -18 (so steady -18), then T_sil blks of silence, then 20 blks of -42 dB!
a18 = 10.0**(-18.0/20.0)
a42 = 10.0**(-42.0/20.0)
print("\n=== Sec 2: Exact T_sil & act_cnt for -1.5 dB drop (20 blks -18 -> T_sil silence -> 20 blks -42) ===")
for Tsil in [12, 14, 15, 16, 17, 18, 20, 25]:
    x = make_segs512([(20, a18), (Tsil, 0.0), (20, a42)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    b0 = 20 + Tsil
    drops = []
    for db in range(0, 12):
        L = get_L512(x, y, b0 + db)
        if L is not None and L < -18.5:
            drops.append((db, L))
            break
    print(f"  Tsil={Tsil:2d} blks ({Tsil*512/SR*1000:5.1f}ms): first_drop={drops}")

# Sec 3: Exact in_gap threshold (20 blks -18 -> 30 blks L_gap -> 20 blks -42)!
print("\n=== Sec 3: Exact in_gap threshold (20 blks -18 -> 30 blks L_gap -> 20 blks -42) ===")
for Lgap in [-38, -40, -42, -44, -46, -48, -50, -52, -55, -60, -70, -80]:
    ag = 10.0**(Lgap/20.0)
    x = make_segs512([(20, a18), (30, ag), (20, a42)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    b0 = 50
    L_end_gap = get_L512(x, y, 49)
    L_after = [get_L512(x, y, b0 + db) for db in [0, 3, 4, 5, 6, 10]]
    print(f"  Lgap={Lgap:3d} (dL={Lgap+18:+3d}): end_gap={L_end_gap:8.4f}  after[0,3,4,5,6,10]=" + " ".join(f"{v:7.3f}" for v in L_after))

# Sec 4: Exact L_act range where -1.5 dB fires (20 blks -18 -> 30 blks silence -> 20 blks L_act)!
print("\n=== Sec 4: Exact L_act range (20 blks -18 -> 30 blks silence -> 20 blks L_act) ===")
for Lact in [-22, -24, -26, -28, -32, -40, -50, -56, -60, -64, -68, -72]:
    aa = 10.0**(Lact/20.0)
    x = make_segs512([(20, a18), (30, 0.0), (20, aa)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    b0 = 50
    vals = [get_L512(x, y, b0 + db) for db in [0, 2, 3, 4, 5, 6, 10]]
    print(f"  Lact={Lact:3d} (dL={Lact+18:+3d}): after[0,2,3,4,5,6,10]=" + " ".join(f"{v:7.3f}" for v in vals))
