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
    # Extract L_eff at every 4096-sample block (every 8 blocks of 512)
    n_frames = len(x) // 2
    n_4k = n_frames // 4096
    out = []
    for k in range(n_4k):
        s0 = k * 4096 + 384
        s1 = k * 4096 + 512
        if s1 + 144 > n_frames:
            out.append(None); continue
        gs = []
        for i in range(s0, s1):
            xv = x[2 * i]
            if abs(xv) > 1e-5:
                gs.append(y[2 * (i + 144)] / xv)
        if len(gs) < 10:
            out.append(None); continue
        gs.sort()
        g_db = 20.0 * math.log10(max(gs[len(gs)//2], 1e-12))
        lo, hi = -45.0, 10.0
        for _ in range(40):
            mid = 0.5*(lo+hi)
            if eval_curve(mid) > g_db: lo = mid
            else: hi = mid
        out.append(0.5*(lo+hi))
    return out

# Test 1: Sweep T_on = 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22s (-12 dBFS -> -22 dBFS for 16s)
print("=== SWEEP T_on: -12 dBFS for T_on s -> -22 dBFS for 16s ===")
print("  T_on |  +2s     +4s     +6s     +8s     +10s    +12s    +14s  | exact k_hit(-21.31) (t_abs)")
for T_on in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]:
    N = SR * (T_on + 16)
    a1 = 10.0**(-12.0/20.0)
    a2 = 10.0**(-22.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    cols = []
    for ds in [2, 4, 6, 8, 10, 12, 14]:
        ki = k0 + int(round(ds * SR / 4096))
        cols.append(f"{L4[ki]:7.3f}" if ki < len(L4) and L4[ki] is not None else "   None")
    k_hit = None
    for ki in range(k0, len(L4)):
        if L4[ki] is not None and L4[ki] <= -21.310:
            k_hit = ki; break
    hit_s = f"k={k_hit:3d} (dt={k_hit-k0:3d} blk = {(k_hit-k0)*4096/SR:5.2f}s, t_abs={k_hit*4096/SR:5.2f}s)" if k_hit else "none"
    print(f"  {T_on:4d}s | " + " ".join(cols) + f" | {hit_s}")

# Test 2: Print block-by-block for T_on=10s and T_on=12s to see the EXACT shape of the curve!
print("\n=== BLOCK-BY-BLOCK dL for T_on=10s and T_on=14s ===")
for T_on in [10, 14]:
    N = SR * (T_on + 15)
    a1 = 10.0**(-12.0/20.0); a2 = 10.0**(-22.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    k0 = (T_on * SR) // 4096
    print(f"\n  --- T_on={T_on}s (k0={k0}) ---")
    for dk in range(0, 175, 4):
        ki = k0 + dk
        if ki < len(L4) and L4[ki] is not None:
            # Convert L4[ki] back to fraction f of -12 dBFS energy:
            # p_total = f*p1 + (1-f)*p2 => f = (p - p2)/(p1 - p2)
            p = 10.0**((L4[ki] + 0.691)/10.0)
            p1 = 10.0**((-13.342 + 0.691)/10.0)
            p2 = 10.0**((-21.320 + 0.691)/10.0)
            f = (p - p2) / (p1 - p2)
            print(f"    k={ki:3d} dk={dk:3d} (dt={dk*4096/SR:5.2f}s): L={L4[ki]:8.4f}  frac_hi={f:+.5f}")
