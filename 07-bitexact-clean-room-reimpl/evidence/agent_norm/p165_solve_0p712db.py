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
a10 = 10.0**(-10.0/20.0)

# Test 1: Vary Lact = -24, -28, -34, -44, -60 after 960 blks -14 + 80 blks sil -> 16 blks Lact -> 8 blks -10 X-ray!
print("=== Test 1: Vary Lact (-14(960) -> 80 sil -> 16 Lact -> 8 blks -10 X-ray) ===")
for Lact in [-22, -24, -28, -34, -44, -60]:
    aa = 10.0**(Lact/20.0)
    x = make_segs512([(960, a14), (80, 0.0), (16, aa), (8, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    L_pre = get_L512(x, y, 1040)
    L_drp = get_L512(x, y, 1055)
    L_xr  = get_L512(x, y, 1060)
    print(f"  Lact={Lact:3d}: L_pre={L_pre:8.4f}  L_drp={L_drp:8.4f} (d={L_drp-L_pre:+.4f})  L_xr={L_xr:8.4f} (dI={L_xr-L_pre:+.4f})")

# Test 2: Vary Ton of -14 (160, 400, 960, 2000 blks of 512 -> different W_tot!) + 80 sil -> 16 blks -44 -> 8 blks -10 X-ray!
print("\n=== Test 2: Vary Ton of -14 (different W_tot!) -> 80 sil -> 16 blks -44 -> 8 blks -10 X-ray ===")
a44 = 10.0**(-44.0/20.0)
for Ton in [160, 320, 640, 960, 1920]:
    x = make_segs512([(Ton, a14), (80, 0.0), (16, a44), (8, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = Ton + 80
    L_pre = get_L512(x, y, b0)
    L_drp = get_L512(x, y, b0 + 15)
    L_xr  = get_L512(x, y, b0 + 20)
    print(f"  Ton={Ton:4d} (k={Ton//8:3d}): L_pre={L_pre:8.4f}  L_drp={L_drp:8.4f}  L_xr={L_xr:8.4f} (dI={L_xr-L_pre:+.4f})")

# Test 3: Vary Tsil = 50, 60, 70, 80, 120, 200, 400 blks of silence after 960 blks -14 -> 16 blks -44 -> 8 blks -10 X-ray!
print("\n=== Test 3: Vary Tsil = 50..400 blks after 960 blks -14 -> 16 blks -44 -> 8 blks -10 X-ray ===")
for Tsil in [50, 60, 70, 80, 120, 200, 400]:
    x = make_segs512([(960, a14), (Tsil, 0.0), (16, a44), (8, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 960 + Tsil
    L_pre = get_L512(x, y, b0)
    L_drp = get_L512(x, y, b0 + 15)
    L_xr  = get_L512(x, y, b0 + 20)
    print(f"  Tsil={Tsil:3d}: L_pre={L_pre:8.4f}  L_drp={L_drp:8.4f} (d={L_drp-L_pre:+.4f})  L_xr={L_xr:8.4f} (dI={L_xr-L_pre:+.4f})")
