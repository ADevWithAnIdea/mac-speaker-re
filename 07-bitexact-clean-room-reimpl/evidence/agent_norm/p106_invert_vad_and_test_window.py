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

print("=== 1. DOES THE CORNER STAY AT T_pre=185 OR MOVE WITH T_pre + dk = CONST?! ===")
# Check T_pre = 160, 170, 175, 180, 185, 186, 187, 190, 195, 200 at dk = 80, 100, 120!
for T_pre in [160, 170, 175, 180, 183, 185, 186, 187, 190, 195, 200]:
    x = make_segs([(T_pre, a14), (130, a16)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L80  = get_L4k(x, y, T_pre + 80)
    L100 = get_L4k(x, y, T_pre + 100)
    L120 = get_L4k(x, y, T_pre + 120)
    print(f"  T_pre={T_pre:3d}: L(80)={L80:9.5f}  L(100)={L100:9.5f}  L(120)={L120:9.5f}")

print("\n=== 2. INVERT 1-POLE dB SMOOTHER (tau=p45) ON VAD p45=2s, 5s, 10s (-14 (300) -> -16, X-RAY!) ===")
a10 = 10.0**(-10.0/20.0)
def xray_L_I(segs, k_probe, ov):
    N = (k_probe + 1) * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        end = min(pos + nb*4096, k_probe*4096)
        for i in range(pos, end):
            v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
            x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
        if pos >= k_probe*4096: break
    for i in range(k_probe*4096, (k_probe+1)*4096):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a10
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    s1 = (k_probe + 1) * 4096
    gs = [y[2*i] / x[2*(i-144)] for i in range(s1 - 128, s1) if abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# Measure dk = 0..40 step 1 for p45 = 1s, 2s, 5s, 10s? Wait: 40*4 = 160 runs too slow; do dk = 5, 6, 10, 11, 20, 21, 30, 31, 40, 41!
dt = 4096.0 / SR
dks = [5, 6, 10, 11, 20, 21, 30, 31, 40, 41, 60, 61]
for p45 in [1.0, 2.0, 5.0, 10.0]:
    ov = [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, p45)]
    c = 1.0 - math.exp(-dt / p45)
    vals = {dk: xray_L_I([(300, a14), (dk, a16)], 300 + dk, ov) for dk in dks}
    row = f"  p45={p45:4.1f}s (c={c:.5f}): "
    for k0 in [5, 10, 20, 30, 40, 60]:
        L0, L1 = vals[k0], vals[k0+1]
        L_in = L0 + (L1 - L0) / c
        row += f"dk{k0+1}:{L_in:8.4f}  "
    print(row)
# Also print default at k0+1 = 6, 11, 21, 31, 41, 61!
ov_d = [("Norm", 28, -18.0)]
row = "  default (raw L_I)   : "
for k0 in [5, 10, 20, 30, 40, 60]:
    v = xray_L_I([(300, a14), (k0+1, a16)], 300 + k0 + 1, ov_d)
    row += f"dk{k0+1}:{v:8.4f}  "
print(row)
