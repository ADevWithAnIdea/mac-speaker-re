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

a14  = 10.0**(-14.0/20.0)
a141 = 10.0**(-14.1/20.0)
a16  = 10.0**(-16.0/20.0)
a10  = 10.0**(-10.0/20.0)
a_up = a14 * (10.0**(2.5/20.0))
a_dn = a14 * (10.0**(-0.5/20.0))

def measure_W(pre_segs, bg_amp=a14, p28=-18.0):
    k0 = sum(n for n, _ in pre_segs)
    x = make_segs(pre_segs + [(4, a10), (8, bg_amp), (1, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    Lb = get_L4k(x, y, k0)
    La = get_L4k(x, y, k0 + 12)
    Pb = 10.0**(Lb/10.0); Pa = 10.0**(La/10.0); P10 = 10.0**(-10.0/10.0)
    dP = Pa - Pb
    W = 4.0 * (P10 - Pb) / dP if dP > 1e-9 else 0.0
    return Lb, W

print("=== 1. DOES THE k=186 CORNER MOVE WHEN p28 CHANGES (-16, -18, -22, -26)? ===")
for p28 in [-16.0, -18.0, -22.0, -26.0]:
    row = f"  p28={p28:5.1f}: "
    for k in [80, 120, 150, 170, 185, 195, 210, 230, 260]:
        Lb, W = measure_W([(k, a14)], p28=p28)
        row += f"k{k}:{W:4.1f}({Lb+14:+.3f}) "
    print(row)

print("\n=== 2. EXACT BLOCK N=0..15 WHEN W STARTS DROPPING AFTER 1(-0.5) DIP ===")
for N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]:
    pre = [(50, a14), (1, a_up), (200, a14), (1, a_dn)] + ([(N, a14)] if N > 0 else [])
    Lb, W = measure_W(pre)
    print(f"  dip + {N:2d}(-14): L_I={Lb:9.5f}  W={W:6.2f}")

print("\n=== 3. WHAT IF WE STAY AT -14.1 AFTER +2.5@50+200(-14) (NO RETURN TO -14.0)? ===")
for N in [5, 10, 20, 50, 100]:
    Lb, W = measure_W([(50, a14), (1, a_up), (200, a14), (N, a141)], bg_amp=a141)
    print(f"  +2.5@50 + 200(-14) + {N:3d}(-14.1): L_I={Lb:9.5f}  W={W:6.2f}")
