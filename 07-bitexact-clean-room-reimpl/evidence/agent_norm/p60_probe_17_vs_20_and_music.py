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

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def run_step(L1, T1, L2, T2):
    N = SR * (T1 + T2)
    a1 = 10.0**(L1/20.0); a2 = 10.0**(L2/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T1 else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    # Extract at end of T1 and every 2s of T2
    res = []
    for ts in [T1 - 0.1, T1 + 2, T1 + 4, T1 + 8, T1 + 12, T1 + 16, T1 + T2 - 0.2]:
        b = int(ts * SR) // 512
        s0 = b * 512 + 384; s1 = (b + 1) * 512
        gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
        gs.sort()
        res.append(inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12))))
    return res

print("=== 1. STEADY-STATE FLOOR OF L1 (10s) -> L2 (24s) ===")
print("  L1 -> L2      |  end1    +2s     +4s     +8s     +12s    +16s    +24s   | L_end - (L2+0.678)")
for L1, L2 in [(-14, -16), (-14, -17), (-14, -17.5), (-14, -18), (-14, -19), (-14, -20), (-14, -24), (-17, -20), (-17, -24), (-20, -24)]:
    vals = run_step(L1, 10, L2, 24)
    p2_db = L2 + 0.6777
    diff = vals[-1] - p2_db
    s = " ".join(f"{v:7.3f}" for v in vals)
    print(f"  {L1:4.1f} -> {L2:5.1f} | {s} | {diff:+.4f} dB")
