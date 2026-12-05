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

dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

# Sec 1: Measure exact W_init(p28) for UP steps: p28 = -18, -22, -26, -30, -34, -40 -> const -14 dB!
# Read at k = 15, 20, 30, 50 with X-ray -11.5 dB!
a14 = 10.0**(-14.0/20.0); P14 = 10.0**(-14.0/10.0)
a115 = 10.0**(-11.5/20.0)
print("=== Sec 1: p28 -> const -14 dB (X-ray -11.5 dB): implied W_old/W_new at k=15,20,30,50 ===")
for p28 in [-18.0, -22.0, -26.0, -30.0, -34.0, -40.0]:
    P0 = 10.0**(p28/10.0)
    row = f"  p28={p28:5.1f}: "
    for k in [15, 20, 30, 50]:
        x = make_segs([(k, a14), (1, a115)])
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
        L = get_L4k(x, y, k)
        P = 10.0**(L/10.0)
        # W_old / W_new = (P14 - P) / (P - P0)
        rat = (P14 - P) / max(P - P0, 1e-12)
        row += f"k{k}:{L:7.3f}(Wo/Wn={rat:.3f})  "
    print(row)

# Sec 2: Measure exact startup of p28=-14 -> const L2 (DOWN) for L2 = -20, -24, -30, -34, -40 in VAD mode (inv L_hist)!
print("\n=== Sec 2: p28=-14 -> const L2 (VAD inv L_hist): implied W_old/W_new at k=6,10,15,20 ===")
for L2 in [-20.0, -24.0, -30.0, -34.0, -40.0]:
    a2 = 10.0**(L2/20.0); P2 = 10.0**(L2/10.0)
    x = make_segs([(25, a2)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    Lv = [get_L4k(x, yv, k) for k in range(25)]
    Lvi = [Lv[0]] + [Lv[k-1] + (Lv[k] - Lv[k-1])/c5 for k in range(1, 25)]
    row = f"  L2={L2:5.1f}: "
    for k in [6, 10, 15, 20]:
        P = 10.0**(Lvi[k]/10.0)
        rat = (P - P2) / max(P14 - P, 1e-12)
        row += f"k{k}:{Lvi[k]:7.3f}(Wo/Wn={rat:.3f})  "
    print(row)

# Sec 3: Check step_transients b=0..110 Oracle vs input! Why did L_ora drop to -18.358 at b=56?!
print("\n=== Sec 3: step_transients Oracle b=0..112 (step 4) ===")
xt = array.array("f"); xt.frombytes((oracle.CAPTURES_DIR / "step_transients_v100_Poff" / "00_in.f32").read_bytes())
rt = array.array("f"); rt.frombytes((oracle.CAPTURES_DIR / "step_transients_v100_Poff" / "01_Norm.f32").read_bytes())
def get_L512(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))
for b in range(0, 112, 4):
    L = get_L512(xt, rt, b)
    s0 = b*512; p512 = sum(xt[2*i]**2 + xt[2*i+1]**2 for i in range(s0, s0+512))/512.0
    Lb = 10.0*math.log10(max(p512, 1e-18))
    print(f"  b={b:3d} (k={b/8:5.2f}): L_ora={L if L is not None else -99:9.5f}  L_in={Lb:7.2f}")
