import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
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

# Test 1: 50/50 alternating 1s of -14 dBFS and 1s of -24 dBFS for 30s!
# Power mean of -14 and -24 = -16.59 dBFS (10*log10(p) = -15.91, BS.1770 = -16.60)
# dB mean of -14 and -24 = -19.00 dBFS (10*log10(p) = -18.32, BS.1770 = -19.01)
print("=== 1. Alternating 1s -14 dBFS / 1s -24 dBFS (duty 50% vs 25% vs 75%) ===")
for duty in [0.25, 0.50, 0.75]:
    N = SR * 30
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-24.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    per = SR * 2
    for i in range(N):
        amp = a1 if (i % per) < int(per * duty) else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    L4 = extract_L_4096(x, y)
    # Look at steady state t=24..28s (min and max over 2s cycle)
    seg = [L4[k] for k in range(int(24*SR/4096), int(28*SR/4096)) if L4[k] is not None]
    p_mean = 10.0*math.log10(duty*10**(-13.322/10) + (1-duty)*10**(-23.322/10)) - 0.691
    db_mean = duty*(-13.322) + (1-duty)*(-23.322) - 0.691
    print(f"  duty={duty:.2f}: L_min={min(seg):7.3f} L_max={max(seg):7.3f} | power_mean(-0.691)={p_mean:7.3f} | db_mean(-0.691)={db_mean:7.3f}")

# Test 2: Detailed curve for T_on=24s (-14 -> -24) every 4 blocks
print("\n=== 2. T_on=24s (-14 -> -24) block-by-block ===")
T_on = 24
N = SR * (T_on + 15)
a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a1 if i < SR*T_on else a2
    v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512)
L4 = extract_L_4096(x, y)
k0 = (T_on * SR) // 4096
for dk in range(0, 165, 6):
    ki = k0 + dk
    if ki < len(L4) and L4[ki] is not None:
        dL = L4[ki] - L4[ki-6] if dk >= 6 else 0.0
        print(f"  dk={dk:3d} ({dk*4096/SR:5.2f}s): L={L4[ki]:8.4f}  dL/6={dL:+7.4f}")
