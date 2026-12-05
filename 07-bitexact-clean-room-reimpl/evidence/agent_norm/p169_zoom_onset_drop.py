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

print("=== Sec 1: Block-by-block dL(db) = L(b0+db) - L(b0-1) for Test 1 (dL = 6.0..15.0) ===")
for dL in [6.0, 6.2, 6.5, 7.0, 7.5, 8.0, 10.0, 15.0]:
    alow = 10.0**((-30.0 - dL)/20.0)
    x = make_segs512([(960, a14), (80, alow), (12, a30)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040; Lpre = get_L512(x, y, b0 - 1)
    row = f"  dL=+{dL:4.1f}: " + " ".join(f"{db}:{get_L512(x,y,b0+db)-Lpre:+.4f}" for db in range(7))
    print(row)

print("\n=== Sec 2: Block-by-block dL(db) for Test 4 (Nr = 4, 8, 12, 16) ===")
for Nr in [4, 8, 12, 16]:
    segs = [(960, a14), (80, a45)]
    for j in range(Nr):
        Lj = -45.0 + 15.0 * (j + 1) / Nr
        segs.append((1, 10.0**(Lj/20.0)))
    segs.append((10, a30))
    x = make_segs512(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040; Lpre = get_L512(x, y, b0 - 1)
    row = f"  Nr={Nr:2d}: " + " ".join(f"{db}:{get_L512(x,y,b0+db)-Lpre:+.3f}" for db in range(min(18, Nr+4)))
    print(row)

print("\n=== Sec 3: What if step occurs at b0 = 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047 (phase mod 8!)? ===")
for off in range(8):
    x = make_segs512([(960, a14), (80 + off, a45), (12, a30)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040 + off; Lpre = get_L512(x, y, b0 - 1)
    row = f"  off={off} (b0={b0}): " + " ".join(f"{db}:{get_L512(x,y,b0+db)-Lpre:+.4f}" for db in range(6))
    print(row)
