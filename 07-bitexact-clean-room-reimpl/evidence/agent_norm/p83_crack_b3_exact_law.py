import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L512(x, y, b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# === 1. BRANCH 2: win=95 vs 96 on step-down -10 dBFS (2s) -> -25 dBFS (1.5s) ===
print("=== 1. BRANCH 2 RELEASE START BLOCK: -10 dBFS (192 blks) -> -25 dBFS ===")
n_b1 = 192; n_b2 = 100
N = (n_b1 + n_b2) * 512
a10 = 10.0**(-10.0/20.0); a25 = 10.0**(-25.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a10 if i < n_b1 * 512 else a25
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v
# Use VAD=0 (p35=1, p34=0) so Branch 3 stays frozen at -18, while B2 is at -14.335!
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 0.0)])
for b in range(n_b1 + 44, n_b1 + 56):
    Lv = get_L512(x, y, b)
    print(f"  b={b} (+{b-n_b1:2d}): L={Lv:10.6f}")

# === 2. BRANCH 3: STEP UP (-24 -> -14) WITH VAD=1 p45=1 vs 10 vs DEFAULT ===
print("\n=== 2. BRANCH 3 STEP UP (-24 dBFS 10s -> -14 dBFS 10s) p45=1 vs 10 vs default ===")
N2 = SR * 20
a24 = 10.0**(-24.0/20.0); a14 = 10.0**(-14.0/20.0)
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    amp = a24 if i < SR*10 else a14
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x2[2*i] = v; x2[2*i+1] = v
for label, ov in [
    ("default (p35=0)", None),
    ("VAD=1 p45=1.0  ", [("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 1.0)]),
    ("VAD=1 p45=10.0 ", [("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
]:
    y2 = oracle.run_box("Norm", x2, 2, block_size=512, overrides=ov)
    pts = [f"+{ds}s:{get_L512(x2, y2, int((10+ds)*SR)//512):7.3f}" for ds in [0, 1, 2, 3, 4, 6, 8]]
    print(f"  {label}: " + " ".join(pts))

# === 3. BRANCH 3: VAD=1 p45=2.0 vs p45=5.0 ON -14 (T_on s) -> -18 (16s), p28=-25 FOR T_on=4, 15, 24s ===
print("\n=== 3. DOES T_on=15s->24s ACCELERATION HAPPEN IN VAD=1 p45=2.0 MODE?! ===")
for T_on in [4, 15, 24]:
    N3 = SR * (T_on + 16)
    a18 = 10.0**(-18.0/20.0)
    x3 = array.array("f", [0.0]*(2*N3))
    for i in range(N3):
        amp = a14 if i < SR*T_on else a18
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x3[2*i] = v; x3[2*i+1] = v
    y3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 2.0)])
    pts = [f"+{ds:2d}s:{get_L512(x3, y3, int((T_on+ds)*SR)//512):7.3f}" for ds in [0, 2, 4, 6, 8, 10, 12, 14]]
    print(f"  VAD=1 p45=2 T={T_on:2d}s: " + " ".join(pts))

# === 4. MEASURE EXACT ASYMPTOTIC per_blk FOR p45 = 1, 2, 5, 10 ON -14 (10s) -> -18 (24s) ===
print("\n=== 4. ASYMPTOTIC DECAY RATE vs p45 (-14 10s -> -18 24s, p28=-25) ===")
N4 = SR * 34
x4 = array.array("f", [0.0]*(2*N4))
for i in range(N4):
    amp = a14 if i < SR*10 else a18
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x4[2*i] = v; x4[2*i+1] = v
for p45 in [1.0, 2.0, 5.0, 10.0]:
    y4 = oracle.run_box("Norm", x4, 2, block_size=512, overrides=[("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, p45)])
    # Extract L at +6, +8, +10, +12, +14, +16, +18, +20, +22s
    vals = [(ds, get_L512(x4, y4, int((10+ds)*SR)//512)) for ds in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]]
    # Find tau from consecutive pairs where L is between -16.5 and -17.9
    taus = []
    for i in range(len(vals)-1):
        d1, L1 = vals[i]; d2, L2 = vals[i+1]
        if -17.90 < L2 < L1 < -16.0:
            # power fraction relative to -18.000
            f1 = 10**(L1/10) - 10**(-1.8); f2 = 10**(L2/10) - 10**(-1.8)
            if f2 > 0 and f1 > f2:
                tau_p = -(d2 - d1) / math.log(f2 / f1)
                tau_db = -(d2 - d1) / math.log((-18.0 - L2) / (-18.0 - L1))
                taus.append(f"{d1}->{d2}s:tp={tau_p:.2f}/tdb={tau_db:.2f}")
    print(f"  p45={p45:4.1f}s: " + " | ".join(taus[:5]))
