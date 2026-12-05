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
a_up = a14 * (10.0**(2.5/20.0))
a_dn = a14 * (10.0**(-1.0/20.0))

print("=== 1. DOES A +2.5 dB PULSE AT k=50 PERSIST FOR 1000 BLOCKS (85 s) ON CONSTANT -14 dBFS?! ===")
for n_after in [100, 200, 300, 500, 800]:
    segs = [(50, a14), (1, a_up), (n_after, a14), (120, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    k0 = 51 + n_after
    print(f"  +2.5dB@50 + {n_after:3d} blks -14 -> -16: L(0)={get_L4k(x,y,k0-1):8.4f}  L(60)={get_L4k(x,y,k0+60):8.4f}  L(80)={get_L4k(x,y,k0+80):8.4f}  L(100)={get_L4k(x,y,k0+100):8.4f}")

print("\n=== 2. COMPARE NO-PULSE vs +2.5dB@50 vs +2.5dB@50 + (-1dB@k_dip) FOR k_dip = 60, 100, 180, 200, 250, 300 ===")
for name, segs in [
    ("NO PULSE (350 blks -14)", [(350, a14), (120, a16)]),
    ("+2.5@50 ONLY",            [(50, a14), (1, a_up), (299, a14), (120, a16)]),
    ("+2.5@50, -1@60",          [(50, a14), (1, a_up), (9, a14), (1, a_dn), (289, a14), (120, a16)]),
    ("+2.5@50, -1@100",         [(50, a14), (1, a_up), (49, a14), (1, a_dn), (249, a14), (120, a16)]),
    ("+2.5@50, -1@180",         [(50, a14), (1, a_up), (129, a14), (1, a_dn), (169, a14), (120, a16)]),
    ("+2.5@50, -1@200",         [(50, a14), (1, a_up), (149, a14), (1, a_dn), (149, a14), (120, a16)]),
    ("+2.5@50, -1@250",         [(50, a14), (1, a_up), (199, a14), (1, a_dn), (99, a14), (120, a16)]),
    ("+2.5@50, -1@300",         [(50, a14), (1, a_up), (249, a14), (1, a_dn), (49, a14), (120, a16)]),
    ("+2.5@250 ONLY (no @50)",  [(250, a14), (1, a_up), (99, a14), (120, a16)]),
    ("+2.5@250, -1@260",        [(250, a14), (1, a_up), (9, a14), (1, a_dn), (89, a14), (120, a16)]),
]:
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  {name:24s}: L0={get_L4k(x,y,349):8.4f}  L60={get_L4k(x,y,410):8.4f}  L80={get_L4k(x,y,430):8.4f}  L100={get_L4k(x,y,450):8.4f}")

print("\n=== 3. FINE SCAN OF DIP AMPLITUDE AT k=250 (after +2.5@50): -0.05 to -1.0 dB ===")
for dB in [0.0, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -1.0]:
    ad = a14 * (10.0**(dB/20.0))
    segs = [(50, a14), (1, a_up), (199, a14), (1, ad), (99, a14), (120, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  dip={dB:+.2f} dB @250: L60={get_L4k(x,y,410):8.4f}  L80={get_L4k(x,y,430):8.4f}  L100={get_L4k(x,y,450):8.4f}")
