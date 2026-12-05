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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-9]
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

# Sec 1: Exact absolute gate in Branch 3: -14 (120x4k) -> L2 (150x4k) for L2 = -68, -70, -72, -74, -76, -80
print("=== Sec 1: Exact absolute gate in Branch 3 (-14(120x4k) -> L2(150x4k)) ===")
for L2 in [-68, -69, -70, -71, -72, -74, -76, -80]:
    a2 = 10.0**(L2/20.0)
    x = make_segs512([(960, a14), (1200, a2)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    dk_u = -1; Lu = -15.1986
    for dk in range(95, 148):
        L = get_L512(x, y, 960 + dk*8 + 7)
        if L is not None and L < -15.25:
            dk_u = dk; Lu = L
            break
    print(f"  L2={L2:3d} dBFS: dk_unfreeze={dk_u:3d}  L={Lu:8.4f}")

# Sec 2: Exact L_up_cap step response at 512-block resolution!
# Start p28 = -22, feed 100x4k = 800 blks of -14 dB -> L_I = -14.0, L_d3_track = -15.342!
# Then at b = 800 (exact 4k boundary) AND at b = 803 (mid-4k!), step to -11.5 dB for 10 blks!
# Watch EVERY SINGLE 512-block b = b0-1 .. b0+8!
a115 = 10.0**(-11.5/20.0)
a125 = 10.0**(-12.5/20.0)
print("\n=== Sec 2: Exact L_up_cap 512-block step response (p28=-22, -14 -> step to L_step at b=803) ===")
for Lst in [-13.0, -12.5, -12.0, -11.0]:
    ast = 10.0**(Lst/20.0)
    x = make_segs512([(803, a14), (10, ast)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -22.0)])
    vals = [get_L512(x, y, 802 + db) for db in range(10)]
    print(f"  Lst={Lst:5.1f} (10*log10(p)-2={Lst-1.334:.3f}):")
    for db, v in enumerate(vals):
        print(f"    b={802+db} (step+{db-1:+2d}): L={v:10.6f}")
