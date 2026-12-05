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
a30 = 10.0**(-30.0/20.0)
a45 = 10.0**(-45.0/20.0)

# Base: 960 blks of -14 -> 80 blks of L_low (so B2 drops below -15.2!) -> 12 blks of L_high!
# Wait: during 80 blks of -45, B2 drops below -15.2 and L_d3 sits flat at -15.1986!
# Then jump to -30!
print("=== Test 1: Exact dL_jump = L_high - L_low (L_high = -30, 80 blks L_low -> 12 blks -30) ===")
for dL in [3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0, 15.0]:
    alow = 10.0**((-30.0 - dL)/20.0)
    x = make_segs512([(960, a14), (80, alow), (12, a30)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040
    Lpre = get_L512(x, y, b0 - 1)
    vals = [get_L512(x, y, b0 + db) for db in range(8)]
    hit = [(db, v - Lpre) for db, v in enumerate(vals) if v < Lpre - 0.5]
    print(f"  dL=+{dL:4.1f} dB (L_low={-30-dL:5.1f}): Lpre={Lpre:.4f}  hit={hit[:2]}")

# Test 2: Exact minimum dip duration T_low AND cooldown between two jumps!
# 960 blks -14 -> 80 blks -45 -> 6 blks -30 (triggers drop #1!) -> T_dip blks -45 -> 12 blks -30 (triggers drop #2?)
print("\n=== Test 2: Exact minimum dip duration T_dip for 2nd -1.5 dB drop (after 1st drop at b0+3) ===")
for Tdip in [1, 2, 3, 4, 5, 6, 8, 12, 16]:
    x = make_segs512([(960, a14), (80, a45), (6, a30), (Tdip, a45), (12, a30)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b1 = 1040; b2 = 1046 + Tdip
    L1 = get_L512(x, y, b1 + 5)
    vals2 = [get_L512(x, y, b2 + db) for db in range(8)]
    hit2 = [(db, v - L1) for db, v in enumerate(vals2) if v < L1 - 0.5]
    print(f"  Tdip={Tdip:2d} blks ({Tdip*512/SR*1000:5.1f}ms): after_1st={L1:.4f}  hit2={hit2[:2]}")

# Test 3: Exact upper ceiling L_high relative to L_d3 = -15.1986! (80 blks silence -> 12 blks L_high)
print("\n=== Test 3: Exact L_high ceiling relative to L_d3 = -15.1986 (80 blks sil -> 12 blks L_high) ===")
for Lhi in [-20.0, -21.0, -21.5, -22.0, -22.5, -23.0, -23.5, -24.0]:
    ahi = 10.0**(Lhi/20.0)
    x = make_segs512([(960, a14), (80, 0.0), (12, ahi)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040
    vals = [get_L512(x, y, b0 + db) for db in range(8)]
    hit = [(db, v + 15.1986) for db, v in enumerate(vals) if v < -15.7]
    print(f"  Lhi={Lhi:5.1f} (Lhi-Ld3={Lhi+15.1986:+5.2f}, Lfast-Ld3={Lhi+0.6656+15.1986:+5.2f}): hit={hit[:2]}")

# Test 4: Does it fire on a RAMP (e.g. +2 dB/blk over 6 blocks) or only sharp step?
print("\n=== Test 4: Ramp rate test (-45 -> -30 over N_ramp blocks of 512) ===")
for Nr in [1, 2, 4, 6, 8, 12, 16]:
    segs = [(960, a14), (80, a45)]
    for j in range(Nr):
        Lj = -45.0 + 15.0 * (j + 1) / Nr
        segs.append((1, 10.0**(Lj/20.0)))
    segs.append((12, a30))
    x = make_segs512(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040
    Lpre = get_L512(x, y, b0 - 1)
    vals = [get_L512(x, y, b0 + db) for db in range(Nr + 10)]
    hit = [(db, v - Lpre) for db, v in enumerate(vals) if v < Lpre - 0.5]
    print(f"  Nr={Nr:2d} blks ({15.0/Nr:4.1f} dB/blk): hit={hit[:2]}")
