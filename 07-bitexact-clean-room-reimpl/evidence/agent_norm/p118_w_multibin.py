import array, math, random, sys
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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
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

a14 = 10.0**(-14.0/20.0)
a10 = 10.0**(-10.0/20.0)

print("=== 1. W ON ALTERNATING 2-LEVEL SIGNALS (16 blks L1 / 16 blks L2 for 320 blks -> 4-blk -10dBFS probe) ===")
# After 320 blks of alternating (16 blks L1, 16 blks L2), end with 16 blks L1, then measure W!
for dL in [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 16.0]:
    a1 = 10.0**(-14.0/20.0)
    a2 = 10.0**((-14.0 - dL)/20.0)
    segs = []
    for _ in range(10):
        segs.append((16, a1))
        segs.append((16, a2))
    # Append 4 blks -10 dBFS, 8 blks a1, 1 blk -10 dBFS
    k0 = 320
    # Wait: compare WITH and WITHOUT the 4-blk -10 dBFS pulse to get exact dP!
    x_ref = make_segs(segs + [(1, a10), (11, a1), (1, a10)])
    # Better: just X-ray at k0 and X-ray at k0+12 with 4 blks of -8 dBFS vs 4 blks of a1!
    a8 = 10.0**(-8.0/20.0)
    # No pulse: 1 blk a8 at k0 (not affecting k0), NO — a8 at k0 DOES enter at k0+2..k0+9!
    # So run TWO runs: Run A = segs + (1 blk a10 at k0 -> reads L_bef),
    # Run B = segs + (4 blks a10) + (8 blks a2) + (1 blk a10 -> reads L_aft),
    # Run C = segs + (4 blks a2)  + (8 blks a2) + (1 blk a10 -> reads L_base_aft)!
    xA = make_segs(segs + [(1, a10)])
    xB = make_segs(segs + [(4, a10), (8, a2), (1, a10)])
    xC = make_segs(segs + [(12, a2), (1, a10)])
    ov = [("Norm", 28, -24.0)]
    yA = oracle.run_box("Norm", xA, 2, block_size=512, overrides=ov)
    yB = oracle.run_box("Norm", xB, 2, block_size=512, overrides=ov)
    yC = oracle.run_box("Norm", xC, 2, block_size=512, overrides=ov)
    Lb = get_L4k(xA, yA, k0)
    La = get_L4k(xB, yB, k0 + 12)
    Lc = get_L4k(xC, yC, k0 + 12)
    Pa = 10.0**(La/10.0); Pc = 10.0**(Lc/10.0); P10 = 10.0**(-10.0/10.0); P2 = 10.0**((-14.0-dL)/10.0)
    W = 4.0 * (P10 - P2) / (Pa - Pc) if Pa > Pc + 1e-9 else 0.0
    print(f"  alt -14 / {-14-dL:5.1f} (dL={dL:4.1f}): L_bef={Lb:8.4f}  L_ctl={Lc:8.4f}  L_pls={La:8.4f} (jump={La-Lc:+.4f})  W={W:6.2f} blks")

print("\n=== 2. CHECK EXACT BIN BOUNDARY FOR L_I SWITCH AT Lbase=-14.00 vs -14.05 (p28=-18) ===")
for Lb in [-14.00, -14.05]:
    a1 = 10.0**(Lb/20.0)
    row = f"  Lbase={Lb:6.2f}: "
    for k in [150, 170, 180, 185, 190, 200, 220]:
        xA = make_segs([(k, a1), (4, a10), (8, a1), (1, a10)])
        yA = oracle.run_box("Norm", xA, 2, block_size=512, overrides=[("Norm", 28, Lb - 4.0)])
        L0 = get_L4k(xA, yA, k); L1 = get_L4k(xA, yA, k + 12)
        P0 = 10.0**(L0/10.0); P1 = 10.0**(L1/10.0); P10 = 10.0**(-10.0/10.0)
        W = 4.0 * (P10 - P0) / (P1 - P0)
        row += f"k{k}:{W:4.1f}({L0:+.3f}) "
    print(row)
