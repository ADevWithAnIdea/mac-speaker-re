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

print("=== SAWTOOTH TEST: -14 dBFS (T_on s) -> -18 dBFS (12 s), p28=-25 ===")
print("  T_on |  +2s     +4s     +6s     +8s     +10s")
for T_on in [4, 8, 12, 15, 16, 17, 18, 20, 24, 28, 32, 36, 40]:
    N = SR * (T_on + 12)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-18.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    pts = []
    for ds in [2, 4, 6, 8, 10]:
        b = int((T_on + ds) * SR) // 512
        s0 = b * 512 + 384; s1 = (b + 1) * 512
        gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
        gs.sort()
        pts.append(f"{inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12))):7.3f}")
    print(f"  {T_on:3d}s | " + " ".join(pts))
