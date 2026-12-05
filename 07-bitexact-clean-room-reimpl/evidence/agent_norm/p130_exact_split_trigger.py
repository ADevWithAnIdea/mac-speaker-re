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
    if not gs: return None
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
dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

print("=== 1. EXACT SPLIT BLOCK BETWEEN default AND VAD inv L_hist FOR -14 (120) -> L2 (dL = 2, 4, 8, 20 dB) ===")
# Use p28 = -14.0 so B3 is unclamped from dk=0!
for dL in [2.0, 4.0, 8.0, 20.0]:
    L2 = -14.0 - dL
    a2 = 10.0**(L2/20.0)
    x = make_segs([(120, a14), (150, a2)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    print(f"\n  -14 (120) -> {L2:.1f} (dL={dL:.0f} dB):")
    for dk in [30, 50, 60, 65, 70, 74, 76, 78, 80, 82, 85, 90, 100, 120]:
        Ld = get_L4k(x, yd, 120 + dk)
        Lv0 = get_L4k(x, yv, 120 + dk - 1); Lv1 = get_L4k(x, yv, 120 + dk)
        Lvi = Lv0 + (Lv1 - Lv0) / c5
        # Compute W_new/W_total from Ld
        P14 = 10.0**(-14.0/10.0); P2 = 10.0**(L2/10.0); Pd = 10.0**(Ld/10.0)
        f_new = (P14 - Pd) / (P14 - P2)
        print(f"    dk={dk:3d}: def={Ld:9.5f}  vad_inv={Lvi:9.5f}  diff={Lvi-Ld:+.5f}  f_new={f_new:.4f}")
