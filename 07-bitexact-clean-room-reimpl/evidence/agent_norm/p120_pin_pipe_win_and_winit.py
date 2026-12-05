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
a12 = 10.0**(-12.0/20.0)
a11 = 10.0**(-11.0/20.0)
a10 = 10.0**(-10.0/20.0)

print("=== 1. EXACT PIPE DELAY & WINDOW LENGTH: 1-blk -10 dBFS PULSE AT k=300 ON -14 dBFS BG ===")
# X-ray at dk = 0..16 using 1 blk of -11 dBFS (Wait: L_up_cap(-11)=-12.32 > -14, B1=-18.32 < -14!)
prev = None
for dk in range(0, 16):
    # Pulse at k=300 (1 blk -10 dBFS), then dk-1 blks of -14, then X-ray 1 blk of -11 at k=300+dk
    if dk == 0:
        segs = [(300, a14), (1, a11)]
    else:
        segs = [(300, a14), (1, a10), (dk - 1, a14), (1, a11)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L = get_L4k(x, y, 300 + dk)
    dL = (L - prev) if prev is not None else 0.0
    print(f"  dk={dk:2d}: L_I={L:10.6f}  dL={dL:+.6f}")
    prev = L

print("\n=== 2. EXACT STARTUP k=1..20 ON p28=-18 -> const -14 dBFS (X-ray with -12 dBFS so B1=-19.32 < -18!) ===")
# With -12 dBFS X-ray (L_up_cap = -13.32 > -14, B1 = -19.32 < -18, B2 = -16.32 but 1 blk < 47 blks so B2 stays -18!):
prev = -18.0
for k in range(1, 22):
    x = make_segs([(k, a14), (1, a12)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L = get_L4k(x, y, k)
    P = 10.0**(L/10.0); P14 = 10.0**(-14.0/10.0); P18 = 10.0**(-18.0/10.0)
    wn_wo = (P - P18) / (P14 - P) if P > P18 + 1e-7 else 0.0
    print(f"  k={k:2d} ({k*4096/SR:5.3f}s): L_I={L:10.6f}  dL={L-prev:+.6f}  W_new/W_old={wn_wo:.6f}")
    prev = L
