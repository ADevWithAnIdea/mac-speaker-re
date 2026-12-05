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
a34 = 10.0**(-34.0/20.0)
a32 = 10.0**(-32.0/20.0)
a36 = 10.0**(-36.0/20.0)
a30 = 10.0**(-30.0/20.0)
a38 = 10.0**(-38.0/20.0)

print("=== 1. KILLER TEST: -14 (120) -> CONSTANT -34 vs ALTERNATING -32/-36 (8+8 blks) vs -30/-38 ===")
alt32_36 = [(8, a32), (8, a36)] * 10
alt30_38 = [(8, a30), (8, a38)] * 10
for name, post in [
    ("const -34",       [(160, a34)]),
    ("alt -32/-36 (8)", alt32_36),
    ("alt -30/-38 (8)", alt30_38),
]:
    x = make_segs([(120, a14)] + post)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    dks = [20, 40, 60, 80, 100, 120, 140, 155]
    vals = [get_L4k(x, y, 120 + dk) for dk in dks]
    diffs = [vals[i+1] - vals[i] for i in range(len(vals)-1)]
    print(f"  {name:16s}: " + " ".join(f"dk{dk}:{v:7.3f}" for dk, v in zip(dks, vals)))
    print(f"    20-blk drops  : " + " ".join(f"{d:+.3f}" for d in diffs))

print("\n=== 2. ALSO TEST p28=-18 -> const -34 vs alt -32/-36 (STARTUP!) ===")
for name, post in [("const -34", [(160, a34)]), ("alt -32/-36 (8)", alt32_36)]:
    x = make_segs(post)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    dks = [30, 50, 70, 90, 110, 130, 150]
    vals = [get_L4k(x, y, dk) for dk in dks]
    print(f"  startup {name:16s}: " + " ".join(f"k{dk}:{v:7.3f}" for dk, v in zip(dks, vals)))

print("\n=== 3. ALSO TEST -14 (120) -> -34 IN VAD=1 (p45=5s), INVERT p45! ===")
x = make_segs([(120, a14), (160, a34)])
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
dt = 4096.0 / SR; c = 1.0 - math.exp(-dt / 5.0)
row = "  VAD inv L_hist: "
for dk in [20, 40, 60, 80, 100, 120, 140]:
    L0 = get_L4k(x, y, 120+dk-1); L1 = get_L4k(x, y, 120+dk)
    Lin = L0 + (L1 - L0) / c
    row += f"dk{dk}:{Lin:7.3f} "
print(row)
