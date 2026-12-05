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

a34 = 10.0**(-34.0/20.0); P34 = 10.0**(-34.0/10.0)

def check_drop(label, Lin, p28, Tons):
    print(f"\n=== {label} (Lin={Lin:.3f}, p28={p28:.1f}) ===")
    a1 = 10.0**(Lin/20.0); P1 = 10.0**(Lin/10.0)
    for Ton in Tons:
        x = make_segs([(Ton, a1), (45, a34)])
        yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
        Ls = [get_L4k(x, yd, Ton + dk) for dk in range(45)]
        fo = [(10.0**(L/10.0) - P34) / (P1 - P34) for L in Ls]
        r30 = fo[30] / fo[29]; W30 = 1.0 / (1.0 - r30)
        r40 = fo[40] / fo[39]; W40 = 1.0 / (1.0 - r40)
        print(f"  Ton={Ton:3d}: L(30)={Ls[30]:8.4f}  W(30)={W30:6.2f}  W(40)={W40:6.2f}")

check_drop("p28=-14.0, Lin=-14.000", -14.000, -14.0, [120, 140, 160, 175, 180, 185, 190, 195, 200, 220])
check_drop("p28=-14.0, Lin=-13.970 (exact same bin?)", -13.970, -14.0, [40, 80, 120, 180, 200])
check_drop("p28=-14.0, Lin=-14.050 (lower bin)", -14.050, -14.0, [40, 80, 120, 180, 200])
check_drop("p28=-14.0, Lin=-13.900 (higher bin)", -13.900, -14.0, [40, 80, 120, 180, 200])
