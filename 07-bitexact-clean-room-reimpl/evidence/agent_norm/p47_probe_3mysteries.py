import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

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

def extract_L(x, y, bs=512):
    n_frames = len(x) // 2
    n_blk = n_frames // bs
    out = []
    for b in range(n_blk):
        s0 = b * bs + bs - 128
        s1 = (b + 1) * bs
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
        g = gs[len(gs) // 2]
        g_db = 20.0 * math.log10(max(g, 1e-12))
        lo, hi = -45.0, 10.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if eval_curve(mid) > g_db: lo = mid
            else: hi = mid
        out.append(0.5 * (lo + hi))
    return out

# === TEST A: Branch 1 release 0 dBFS -> low_db (after 2s warmup at -30 dBFS) ===
print("=== TEST A: Branch 1 release 0 dBFS -> -15 / -25 / -50 dBFS ===")
N_a = SR * 4
sin_a = [math.sin(2.0 * math.pi * 1000.0 * i / SR) for i in range(N_a)]
for low_db in [-15.0, -25.0, -50.0]:
    a_warm = 10.0 ** (-30.0 / 20.0)
    a_lo = 10.0 ** (low_db / 20.0)
    x = array.array("f", [0.0] * (2 * N_a))
    for i in range(N_a):
        if i < SR * 2: amp = a_warm
        elif i < int(SR * 2.5): amp = 1.0
        else: amp = a_lo
        v = sin_a[i] * amp
        x[2 * i] = v; x[2 * i + 1] = v
    y_ref = oracle.run_box("Norm", x, 2, block_size=512)
    y_our = Stage01Norm().process_interleaved(x, 2, block_size=512)
    Lr = extract_L(x, y_ref, 512)
    Lo = extract_L(x, y_our, 512)
    print(f"\n  low_db = {low_db} dBFS (t=2.50..2.75s, blk=234..258):")
    for b in range(234, 258):
        if Lr[b] is not None and Lo[b] is not None:
            print(f"    b={b} ({b*512/SR:.3f}s): ref={Lr[b]:8.4f} ours={Lo[b]:8.4f} err={Lr[b]-Lo[b]:+8.4f}")

# === TEST B: Branch 3 forgetting kernel (-12 dBFS for T_on s -> -22 dBFS for 15s) ===
print("\n=== TEST B: Branch 3 forgetting kernel (-12 dBFS for T_on s -> -22 dBFS for 15s) ===")
for T_on in [4, 10, 20]:
    N = SR * (T_on + 15)
    a1 = 10.0 ** (-12.0 / 20.0)
    a2 = 10.0 ** (-22.0 / 20.0)
    x = array.array("f", [0.0] * (2 * N))
    for i in range(N):
        amp = a1 if i < SR * T_on else a2
        v = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x[2 * i] = v; x[2 * i + 1] = v
    y_ref = oracle.run_box("Norm", x, 2, block_size=512)
    Lr = extract_L(x, y_ref, 512)
    b0 = (T_on * SR) // 512
    pts = []
    for dt_s in [0, 1, 2, 4, 6, 8, 10, 12, 14]:
        bi = b0 + (dt_s * SR) // 512
        if bi < len(Lr) and Lr[bi] is not None:
            pts.append(f"+{dt_s:2d}s:{Lr[bi]:7.3f}")
    print(f"  T_on={T_on:2d}s: " + " ".join(pts))
