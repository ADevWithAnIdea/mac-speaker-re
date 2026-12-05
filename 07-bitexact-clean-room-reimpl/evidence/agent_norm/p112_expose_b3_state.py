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
a_p08 = a14 * (10.0**(0.8/20.0))
a_m05 = a14 * (10.0**(-0.5/20.0))
a139 = 10.0**(-13.9/20.0)
a141 = 10.0**(-14.1/20.0)

print("=== 1. TEST +0.8dB PERSISTENCE, -0.5dB ON ALREADY-FAST, AND STEP TO -13.9 / -14.1 ===")
cases = [
    ("300(-14) -> -16 (FAST)",                     [(300, a14), (120, a16)]),
    ("300(-14) +1(-0.5) +100(-14) -> -16",         [(300, a14), (1, a_m05), (100, a14), (120, a16)]),
    ("300(-14) +1(+0.8) +100(-14) -> -16",         [(300, a14), (1, a_p08), (100, a14), (120, a16)]),
    ("300(-14) +1(+0.8) +400(-14) -> -16",         [(300, a14), (1, a_p08), (400, a14), (120, a16)]),
    ("300(-14) +1(+0.8) +100(-14) +1(-0.5)+100->16",[(300, a14), (1, a_p08), (100, a14), (1, a_m05), (100, a14), (120, a16)]),
    ("300(-14) +50(-13.9) -> -16",                 [(300, a14), (50, a139), (120, a16)]),
    ("300(-14) +200(-13.9) -> -16",                [(300, a14), (200, a139), (120, a16)]),
    ("300(-14) +50(-14.1) -> -16",                 [(300, a14), (50, a141), (120, a16)]),
    ("300(-14) +200(-14.1) -> -16",                [(300, a14), (200, a141), (120, a16)]),
]
for name, segs in cases:
    x = make_segs(segs)
    k0 = sum(n for n, _ in segs[:-1])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  {name:46s}: L60={get_L4k(x,y,k0+60):8.4f}  L80={get_L4k(x,y,k0+80):8.4f}  L100={get_L4k(x,y,k0+100):8.4f}")

print("\n=== 2. COMPARE FULL CURVE dk=50..160: FAST (300(-14)->-16) vs SLOW (300(-14)+1(+0.8)+100(-14)->-16) ===")
xF = make_segs([(300, a14), (170, a16)])
yF = oracle.run_box("Norm", xF, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
xS = make_segs([(300, a14), (1, a_p08), (100, a14), (170, a16)])
yS = oracle.run_box("Norm", xS, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
print("  dk    L_FAST      dL_F      L_SLOW      dL_S      S-F")
for dk in [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120, 130, 140, 160]:
    LF = get_L4k(xF, yF, 300+dk); LFp = get_L4k(xF, yF, 300+dk-1)
    LS = get_L4k(xS, yS, 401+dk); LSp = get_L4k(xS, yS, 401+dk-1)
    print(f"  {dk:3d}  {LF:10.6f} {LF-LFp:+.6f}  {LS:10.6f} {LS-LSp:+.6f}  {LS-LF:+.6f}")

print("\n=== 3. DOES +0.8dB ALSO SLOW DOWN *STEP-UP* (-24 -> -14)? ===")
a24 = 10.0**(-24.0/20.0)
a24_p08 = a24 * (10.0**(0.8/20.0))
for name, segs in [
    ("300(-24) -> -14",                 [(300, a24), (70, a14)]),
    ("300(-24) +1(+0.8)+100(-24) -> -14",[(300, a24), (1, a24_p08), (100, a24), (70, a14)]),
]:
    x = make_segs(segs)
    k0 = sum(n for n, _ in segs[:-1])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
    print(f"  {name:36s}: dk20={get_L4k(x,y,k0+20):8.4f}  dk30={get_L4k(x,y,k0+30):8.4f}  dk40={get_L4k(x,y,k0+40):8.4f}")
