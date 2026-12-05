import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

def eval_curve(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5
    k = int(math.floor(u))
    t = u - k
    w0 = ((1.0 - t) ** 3) / 6.0
    w1 = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    w2 = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    w3 = (t ** 3) / 6.0
    return (w0 * pwl(T + 5.5 * (k - 1)) + w1 * pwl(T + 5.5 * k)
          + w2 * pwl(T + 5.5 * (k + 1)) + w3 * pwl(T + 5.5 * (k + 2)))

def extract_L_4096(x, y):
    n_frames = len(x) // 2
    n_4k = n_frames // 4096
    out = []
    for k in range(n_4k):
        s0 = k * 4096 + 384; s1 = k * 4096 + 512
        if s1 + 144 > n_frames: out.append(None); continue
        gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
        if len(gs) < 10: out.append(None); continue
        gs.sort()
        g_db = 20.0 * math.log10(max(gs[len(gs)//2], 1e-12))
        lo, hi = -45.0, 10.0
        for _ in range(40):
            mid = 0.5*(lo+hi)
            if eval_curve(mid) > g_db: lo = mid
            else: hi = mid
        out.append(0.5*(lo+hi))
    return out

# 1. Where does -14 -> -24 settle after 40 seconds?
print("=== 1. Long tail of -14 dBFS (10s) -> -24 dBFS (35s) ===")
N = SR * 45
a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a1 if i < SR*10 else a2
    v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512)
L4 = extract_L_4096(x, y)
k0 = (10 * SR) // 4096
for dt in [0, 2, 5, 10, 12, 13, 14, 15, 16, 18, 20, 25, 30, 34]:
    ki = k0 + int(round(dt * SR / 4096))
    print(f"  +{dt:2d}s (k={ki:3d}): L={L4[ki]:.5f}")

# 2. Step UP: -24 dBFS (T_on s) -> -14 dBFS (20s) for T_on = 4, 10, 16, 20, 30s
print("\n=== 2. Step UP: -24 dBFS (T_on s) -> -14 dBFS (16s) ===")
for T_on in [4, 10, 16, 20, 30]:
    N = SR * (T_on + 16)
    a1 = 10.0**(-24.0/20.0); a2 = 10.0**(-14.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    cols = []
    for ds in [0, 1, 2, 4, 6, 8, 10, 12, 14]:
        ki = k0 + int(round(ds * SR / 4096))
        cols.append(f"{L4[ki]:7.3f}" if ki < len(L4) and L4[ki] is not None else "   None")
    print(f"  T={T_on:2d}s: " + " ".join(cols))

# 3. Check -14 (T1) -> -18 (T2) -> -24 (15s) to see if T=16s is wall-clock or per-loudness-level!
print("\n=== 3. Constant -14 -> step to -24 with DIFFERENT initial silence (0s vs 10s silence before -14) ===")
for T_sil in [0, 10]:
    T_on = 12
    N = SR * (T_sil + T_on + 15)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-24.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(SR*T_sil, N):
        amp = a1 if i < SR*(T_sil + T_on) else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = ((T_sil + T_on) * SR) // 4096
    cols = []
    for ds in [0, 2, 4, 6, 8, 10, 12, 14]:
        ki = k0 + int(round(ds * SR / 4096))
        cols.append(f"{L4[ki]:7.3f}" if ki < len(L4) and L4[ki] is not None else "   None")
    print(f"  T_sil={T_sil:2d}s, T_on=12s: " + " ".join(cols))
