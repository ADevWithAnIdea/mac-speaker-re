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
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*k+5.5) + w3*pwl(T+5.5*(k+2))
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

print("=== 1. TEST BASE LEVEL SWEEP (-14.00 .. -15.00 dBFS) FOR NO-PULSE vs +2.5@50 vs +2.5@50,-1@250 ===")
for Lbase in [-14.00, -14.05, -14.10, -14.15, -14.20, -14.25, -14.30, -14.50, -14.75, -15.00]:
    a1 = 10.0**(Lbase/20.0)
    a2 = 10.0**((Lbase - 2.0)/20.0)
    a_up = 10.0**((Lbase + 2.5)/20.0)
    a_dn = 10.0**((Lbase - 1.0)/20.0)
    ov = [("Norm", 28, Lbase - 4.0)]
    x_np = make_segs([(350, a1), (100, a2)])
    x_pu = make_segs([(50, a1), (1, a_up), (299, a1), (100, a2)])
    x_pd = make_segs([(50, a1), (1, a_up), (199, a1), (1, a_dn), (99, a1), (100, a2)])
    y_np = oracle.run_box("Norm", x_np, 2, block_size=512, overrides=ov)
    y_pu = oracle.run_box("Norm", x_pu, 2, block_size=512, overrides=ov)
    y_pd = oracle.run_box("Norm", x_pd, 2, block_size=512, overrides=ov)
    d_np = get_L4k(x_np, y_np, 430) - Lbase
    d_pu = get_L4k(x_pu, y_pu, 430) - Lbase
    d_pd = get_L4k(x_pd, y_pd, 430) - Lbase
    print(f"  Lbase={Lbase:6.2f}: dL(80) no_pulse={d_np:+.5f}  +2.5@50={d_pu:+.5f}  +2.5@50,-1@250={d_pd:+.5f}  (diff pu-np={d_pu-d_np:+.5f})")

print("\n=== 2. CHECK EXACT DIP THRESHOLD AT Lbase=-14.00 vs -14.05 vs -14.10 ===")
for Lbase in [-14.00, -14.05, -14.10]:
    a1 = 10.0**(Lbase/20.0); a2 = 10.0**((Lbase-2.0)/20.0); a_up = 10.0**((Lbase+2.5)/20.0)
    ov = [("Norm", 28, Lbase - 4.0)]
    row = f"  Lbase={Lbase:6.2f}: "
    for dip in [-0.05, -0.10, -0.12, -0.14, -0.16, -0.18, -0.20, -0.50]:
        ad = 10.0**((Lbase + dip)/20.0)
        x = make_segs([(50, a1), (1, a_up), (199, a1), (1, ad), (99, a1), (100, a2)])
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
        d = get_L4k(x, y, 430) - Lbase
        row += f"{dip:+.2f}:{d:+.3f} "
    print(row)

print("\n=== 3. COMPARE FULL TRACE OF +2.5@50 (SLOW) vs +2.5@50,-1@100 (FAST) AT k=50..450 (X-RAY @349!) ===")
a14 = 10.0**(-14.0/20.0); a16 = 10.0**(-16.0/20.0); a_up = a14*(10.0**(2.5/20.0)); a_dn = a14*(10.0**(-1.0/20.0))
a10 = 10.0**(-10.0/20.0)
for name, segs_pre in [
    ("NO PULSE",         [(350, a14)]),
    ("+2.5@50 ONLY",     [(50, a14), (1, a_up), (299, a14)]),
    ("+2.5@50, -1@100",  [(50, a14), (1, a_up), (49, a14), (1, a_dn), (249, a14)]),
]:
    x = make_segs(segs_pre + [(1, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    LI_350 = get_L4k(x, y, 350)
    print(f"  {name:18s}: X-RAY L_I(350) = {LI_350:.6f}")
