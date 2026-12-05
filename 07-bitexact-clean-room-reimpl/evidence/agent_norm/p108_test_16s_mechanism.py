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
a16 = 10.0**(-16.0/20.0)

print("=== TEST 1: VARY PULSE POSITION k_p (1-blk +2.5 dB pulse at k_p, step -14->-16 at k=350) ===")
amp_u = a14 * (10.0**(2.5/20.0))
for k_p in [150, 200, 230, 260, 290, 320]:
    segs = [(k_p, a14), (1, amp_u), (350 - k_p - 1, a14), (180, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    # Find dk where h(dk)/h(dk-1) peaks (maximum upward inflection / bump)!
    L0 = get_L4k(x, y, 349)
    P0 = 10.0**(L0/10.0); Pinf = 10.0**(-16.0/10.0)
    rems = [(10.0**(get_L4k(x, y, 350+dk)/10.0) - Pinf)/(P0 - Pinf) for dk in range(175)]
    hs = [rems[dk-1] - rems[dk] for dk in range(1, 175)]
    # Find max h[dk]/h[dk-1] for dk in 20..165
    best_r = (0, 0)
    for dk in range(20, 165):
        if hs[dk-1] > 1e-4:
            r = hs[dk] / hs[dk-1]
            if r > best_r[0]: best_r = (r, dk + 1)
    L30 = get_L4k(x, y, 350 + 30)
    L60 = get_L4k(x, y, 350 + 60)
    L100 = get_L4k(x, y, 350 + 100)
    age_at_bump = (350 + best_r[1]) - k_p
    print(f"  k_p={k_p:3d} (age@350={350-k_p:3d}): L30={L30:8.4f} L60={L60:8.4f} L100={L100:8.4f} | bump@dk={best_r[1]:3d} (max_r={best_r[0]:.5f}, total_age={age_at_bump:3d} blks = {age_at_bump*4096/SR:5.2f}s)")

print("\n=== TEST 2: VARY PULSE HEIGHT (+0.5, +1.0, +2.5, +5.0 dB AND -2.5, -6.0 dB DIP!) AT k_p=250 ===")
# Note: to keep L_det3 unclamped even for negative dips, put a tiny +2.5dB unclamp pulse WAY earlier at k=50 (300 blks before step!),
# and then the test perturbation at k_p = 250!
for dB in [0.0, +0.5, +1.0, +2.0, +2.5, +5.0, -1.0, -2.5, -6.0, -20.0]:
    amp_t = a14 * (10.0**(dB/20.0))
    segs = [(50, a14), (1, amp_u), (199, a14), (1, amp_t), (99, a14), (140, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L0 = get_L4k(x, y, 349)
    L20 = get_L4k(x, y, 350 + 20)
    L40 = get_L4k(x, y, 350 + 40)
    L80 = get_L4k(x, y, 350 + 80)
    L120 = get_L4k(x, y, 350 + 120)
    print(f"  dB={dB:+6.1f} @k=250: L0={L0:8.4f}  L20={L20:8.4f}  L40={L40:8.4f}  L80={L80:8.4f}  L120={L120:8.4f}")
