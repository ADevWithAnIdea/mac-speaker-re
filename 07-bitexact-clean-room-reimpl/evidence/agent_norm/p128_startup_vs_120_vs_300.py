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
    if not gs: return None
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
a34 = 10.0**(-34.0/20.0)

print("=== 1. -14 (T_pre) -> -34 (160 blks) WITH p28=-14.0 (NO B2 FLOOR ABOVE -18.3? WAIT: p28=-14 -> B2 starts at -14 and drops to -33.3 with tau=2.316s!) ===")
# Check both p28=-14 (zero startup step!) and p28=-18 (for T_pre>=20)!
for p28 in [-14.0, -18.0]:
    print(f"\n--- p28 = {p28:.1f} ---")
    for T_pre in [0, 15, 30, 60, 120, 200, 300]:
        if p28 == -18.0 and T_pre == 0: continue
        segs = ([(T_pre, a14)] if T_pre > 0 else []) + [(160, a34)]
        x = make_segs(segs)
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
        dks = [20, 40, 60, 80, 100, 120, 150]
        vals = [get_L4k(x, y, T_pre + dk) for dk in dks]
        # Slope at dk=80->120
        slp = (vals[5] - vals[3]) / 40.0
        print(f"  T_pre={T_pre:3d}: " + " ".join(f"dk{dk}:{v:7.3f}" for dk, v in zip(dks, vals)) + f" | dL/blk(80..120)={slp:+.4f}")
