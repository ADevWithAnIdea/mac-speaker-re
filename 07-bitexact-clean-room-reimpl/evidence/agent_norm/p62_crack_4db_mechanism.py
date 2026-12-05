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

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def run_end(L1, L2, ov=None):
    T1, T2 = 10, 22
    N = SR * (T1 + T2)
    a1 = 10.0**(L1/20.0); a2 = 10.0**(L2/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T1 else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    b = int((T1 + T2 - 0.2) * SR) // 512
    s0 = b * 512 + 384; s1 = (b + 1) * 512
    gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

print("=== 1. L1 = -11.0 -> L2 = -14.0 .. -16.5 ===")
for L2 in [-14.0, -14.8, -15.0, -15.2, -15.5, -15.7, -16.0]:
    Le = run_end(-11.0, L2)
    print(f"  -11 -> {L2:6.2f}: L_end={Le:8.4f}  (L_end - L2 = {Le - L2:+.4f})")

print("\n=== 2. L1 = -14.0 -> L2 = -18.4 WITH p28=-25 (exp_reset) ===")
for L2 in [-17.8, -18.0, -18.2, -18.5, -18.8]:
    Le = run_end(-14.0, L2, ov=[("Norm", 28, -25.0)])
    print(f"  p28=-25, -14 -> {L2:6.2f}: L_end={Le:8.4f}  (L_end - L2 = {Le - L2:+.4f})")

print("\n=== 3. L1 = -20.0 -> L2 = -23.0 .. -26.0 (BELOW -18!) ===")
for L2 in [-23.0, -23.8, -24.0, -24.5, -25.0]:
    Le = run_end(-20.0, L2)
    print(f"  -20 -> {L2:6.2f}: L_end={Le:8.4f}  (L_end - L2 = {Le - L2:+.4f})")

print("\n=== 4. CONSTANT TONE FROM t=0 (NO STEP! T=25s) AT L = -14, -17, -18, -19, -20, -24 ===")
for L in [-14.0, -17.0, -18.0, -19.0, -20.0, -24.0]:
    Le = run_end(L, L)
    print(f"  const {L:5.1f}: L_end={Le:8.4f}  (L_end - L = {Le - L:+.4f}, L_end - p_db = {Le - (L+0.6777):+.4f})")
