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
a_dn = a14 * (10.0**(-0.5/20.0))

print("=== 1. AFTER +2.5@250, WHEN DOES -0.5@k_dip FLIP IT BACK TO FAST? (step at k=450!) ===")
for dt_dip in [None, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150]:
    if dt_dip is None:
        segs = [(250, a14), (1, a_up), (199, a14), (100, a16)]
    else:
        segs = [(250, a14), (1, a_up), (dt_dip - 1, a14), (1, a_dn), (199 - dt_dip, a14), (100, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  dt_dip={str(dt_dip):>4s}: L(450+60)={get_L4k(x,y,510):8.4f}  L(450+80)={get_L4k(x,y,530):8.4f}")

print("\n=== 2. CAN WE ALSO TRIGGER SLOW WITH A TINY +0.2 dB PULSE (NO B1/B2/RISE-GUARD SNAP!)? ===")
# Start from NO PULSE (300 blks of -14, already FAST!), inject +dB (1 blk) at k=300, then 100 blks of -14, then -16!
for dB in [0.0, +0.1, +0.2, +0.5, +0.8, +1.0, +1.5, +2.0, +2.5, +5.0]:
    ap = a14 * (10.0**(dB/20.0))
    segs = [(300, a14), (1, ap), (99, a14), (100, a16)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  pulse={dB:+4.1f} dB @300: L0={get_L4k(x,y,399):8.4f}  L60={get_L4k(x,y,460):8.4f}  L80={get_L4k(x,y,480):8.4f}")

print("\n=== 3. WHAT IF WE DO THE EXACT SAME THING IN VAD=1 MODE (p45=5s)? ===")
for name, segs in [
    ("NO PULSE",       [(350, a14), (130, a16)]),
    ("+2.5@50 ONLY",   [(50, a14), (1, a_up), (299, a14), (130, a16)]),
    ("+2.5@50,-0.5@250",[(50, a14), (1, a_up), (199, a14), (1, a_dn), (99, a14), (130, a16)]),
]:
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    print(f"  [VAD p45=5s] {name:18s}: L0={get_L4k(x,y,349):8.4f}  L100={get_L4k(x,y,450):8.4f}  L120={get_L4k(x,y,470):8.4f}")
