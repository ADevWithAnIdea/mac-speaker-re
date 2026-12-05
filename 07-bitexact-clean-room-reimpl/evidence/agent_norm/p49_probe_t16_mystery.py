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

# 1. Check T_on = 15, 16, 17, 18, 25, 35s with -14 dBFS -> -24 dBFS (fully below T=-12!)
print("=== 1. Fine sweep T_on = 4, 8, 12, 15, 16, 17, 18, 24, 32s: -14 dBFS -> -24 dBFS ===")
for T_on in [4, 8, 12, 15, 16, 17, 18, 24, 32]:
    N = SR * (T_on + 16)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-24.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    cols = []
    for ds in [0, 2, 4, 6, 8, 10, 12, 14]:
        ki = k0 + int(round(ds * SR / 4096))
        cols.append(f"{L4[ki]:7.3f}" if ki < len(L4) and L4[ki] is not None else "   None")
    # find exact first drop below L4[k0]-0.01 and hit below -23.3
    k_st = next((ki for ki in range(k0, len(L4)) if L4[ki] is not None and L4[ki] < L4[k0] - 0.01), None)
    k_en = next((ki for ki in range(k0, len(L4)) if L4[ki] is not None and L4[ki] <= -23.30), None)
    print(f"  T={T_on:2d}s: " + " ".join(cols) + f" | st=+{k_st-k0 if k_st else -1:2d} en=+{k_en-k0 if k_en else -1:3d}")

# 2. Check constant -14 dBFS for 40s: does L EVER change?
print("\n=== 2. Constant -14 dBFS for 35s ===")
N = SR * 35
a1 = 10.0**(-14.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR)*a1
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512)
L4 = extract_L_4096(x, y)
for ts in [1, 2, 4, 8, 12, 16, 17, 18, 20, 25, 30, 34]:
    ki = int(round(ts * SR / 4096))
    print(f"  t={ts:2d}s (k={ki:3d}): L={L4[ki]:.5f}")
