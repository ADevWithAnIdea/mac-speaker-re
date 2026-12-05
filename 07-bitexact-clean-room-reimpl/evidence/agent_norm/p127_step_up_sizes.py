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
a11 = 10.0**(-11.0/20.0)

print("=== 1. STARTUP STEP-UP vs STEP SIZE: p28 = -18, -22, -26, -30, -34, -40 -> const -14 dBFS ===")
# X-ray with -11 dBFS at k = 15, 20, 30, 50, 80 (B1=-18.3, B2=-18 -> wait: for p28 <= -22, at -14 dBFS B2 attacks to -18.32, so B3 > -18.32 is completely visible even WITHOUT X-ray, and X-ray lifts L_up_cap to -12.32!)
for p28 in [-18.0, -22.0, -26.0, -30.0, -34.0, -40.0]:
    P0 = 10.0**(p28/10.0); P14 = 10.0**(-14.0/10.0)
    row = f"  p28={p28:5.1f} -> -14: "
    for k in [15, 20, 30, 50, 80]:
        x = make_segs([(k, a14), (1, a11)])
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
        L = get_L4k(x, y, k)
        P = 10.0**(L/10.0)
        wn_wo = (P - P0) / (P14 - P) if P14 > P > P0 else 0.0
        row += f"k{k}:{L:7.3f}(r={wn_wo:5.2f}) "
    print(row)

print("\n=== 2. STEADY-STATE STEP-UP: -14-dL (120 blks) -> -14 dBFS FOR dL = 4, 8, 10, 12, 16, 20 dB ===")
# Use 120 blks of L1 (so W is ~70, before k=185!), then step UP to -14 dBFS and measure dk = 10, 20, 30, 50!
for dL in [4.0, 8.0, 10.0, 12.0, 16.0, 20.0]:
    L1 = -14.0 - dL
    a1 = 10.0**(L1/20.0)
    P1 = 10.0**(L1/10.0); P14 = 10.0**(-14.0/10.0)
    row = f"  {L1:5.1f} (120) -> -14 (dL={dL:4.1f}): "
    for dk in [10, 20, 30, 50]:
        x = make_segs([(120, a1), (dk, a14), (1, a11)])
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, L1)])
        L = get_L4k(x, y, 120 + dk)
        P = 10.0**(L/10.0)
        wn_wo = (P - P1) / (P14 - P) if P14 > P > P1 else 0.0
        row += f"dk{dk}:{L:7.3f}(r={wn_wo:5.2f}) "
    print(row)

print("\n=== 3. STEADY-STATE STEP-DOWN: -14 (120 blks) -> -14-dL FOR dL = 2, 4, 8, 12, 16, 20 dB ===")
for dL in [2.0, 4.0, 8.0, 12.0, 16.0, 20.0]:
    L2 = -14.0 - dL
    a2 = 10.0**(L2/20.0)
    P14 = 10.0**(-14.0/10.0); P2 = 10.0**(L2/10.0)
    row = f"  -14 (120) -> {L2:5.1f} (dL={dL:4.1f}): "
    for dk in [20, 40, 60, 80]:
        x = make_segs([(120, a14), (dk, a2), (1, a11)])
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
        L = get_L4k(x, y, 120 + dk)
        P = 10.0**(L/10.0)
        wn_wo = (P14 - P) / (P - P2) if P14 > P > P2 else 0.0
        row += f"dk{dk}:{L:7.3f}(r={wn_wo:5.2f}) "
    print(row)
