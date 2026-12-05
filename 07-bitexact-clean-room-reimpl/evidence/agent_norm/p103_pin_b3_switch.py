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

a20 = 10.0**(-20.0/20.0)
a16 = 10.0**(-16.0/20.0)
a14 = 10.0**(-14.0/20.0)

def make_segs(segs):
    # segs = [(n_blks, amp), ...]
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

print("=== 1. FINE SCAN OF T_pre=150..250 ON -14 (T_pre) -> -16 (p28=-18) ===")
for T_pre in [150, 165, 175, 180, 185, 190, 195, 200, 205, 210, 220, 230, 240, 260]:
    x = make_segs([(T_pre, a14), (100, a16)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L60 = get_L4k(x, y, T_pre + 60)
    L80 = get_L4k(x, y, T_pre + 80)
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:6.3f}s): L(dk=60)={L60:9.5f}  L(dk=80)={L80:9.5f}")

print("\n=== 2. DOES THE SWITCH HAPPEN ONCE AT STARTUP OR EVERY TIME? (-14 (300) -> -16 (T2) -> -18) ===")
a18 = 10.0**(-18.0/20.0)
for T2 in [100, 180, 220, 300]:
    x = make_segs([(300, a14), (T2, a16), (100, a18)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L0 = get_L4k(x, y, 300 + T2 - 1)
    L20 = get_L4k(x, y, 300 + T2 + 20)
    L50 = get_L4k(x, y, 300 + T2 + 50)
    L80 = get_L4k(x, y, 300 + T2 + 80)
    print(f"  after 300(-14), T2={T2:3d}(-16) -> -18: L0={L0:8.4f}  dk20={L20:8.4f}  dk50={L50:8.4f}  dk80={L80:8.4f}")

print("\n=== 3. DOES SILENCE COUNT TOWARD THE T_pre=185 SWITCH? (90 blks -14 + 90 blks SIL + 90 blks -14 -> -16) ===")
for n_sil in [0, 60, 90]:
    # Total active = 180 blks in all 3 cases; total wall-clock = 180, 240, 270 blks!
    x = make_segs([(90, a14), (n_sil, 0.0), (90, a14), (100, a16)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    k0 = 180 + n_sil
    print(f"  active=180, sil={n_sil:2d} (wall={k0:3d}): L(dk=60)={get_L4k(x,y,k0+60):9.5f}  L(dk=80)={get_L4k(x,y,k0+80):9.5f}")

print("\n=== 4. EXACT DECAY LAW ON LARGE STEP -14 (300) -> -20 (200) (p28=-24): default vs VAD p45=5s ===")
# Note: during -14 -> -20, B1 stays at -20.32, B2 starts at -18.32 -> drops to -19.32 (wait: at -14, B2 L_m5=-18.32! So B2 sits at -18.32, then during -20 L_m0=-19.32 so B2 drops from -18.32 -> -19.32 faster than B3!)
x = make_segs([(300, a14), (200, a20)])
for label, ov in [("default", [("Norm", 28, -24.0)]),
                  ("VAD p45=5s", [("Norm", 28, -24.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])]:
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    print(f"\n  [{label}] -14 (300) -> -20:")
    Pinf = 10.0**(-20.0/10.0)
    for dk in [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 195]:
        L = get_L4k(x, y, 300 + dk)
        Lp = get_L4k(x, y, 300 + dk - 1)
        dL = L - Lp
        P = 10.0**(L/10.0); Pp = 10.0**(Lp/10.0)
        dP_rel = (P - Pp) / (Pp - Pinf) if Pp > Pinf + 1e-6 else 0.0
        dL_rel = dL / (Lp - (-20.0)) if Lp > -19.99 else 0.0
        print(f"    dk={dk:3d}: L={L:9.5f}  dL={dL:+.5f}  dL/(L+20)={dL_rel:+.5f}  dP/(P-P20)={dP_rel:+.5f}")
