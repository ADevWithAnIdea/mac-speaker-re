import math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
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

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def get_L_blk(xin, y, b):
    gs = []
    for i in range(b * 512 + 256, (b + 1) * 512):
        if i - 144 < 0: continue
        xv = xin[2 * (i - 144)]
        if abs(xv) > 1e-4:
            gs.append(y[2 * i] / xv)
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

clips = ["system_sounds", "music_synth", "stepped_pink", "speech", "step_transients"]
for clip in clips:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    yref = oracle.read_f32(cap_dir / "01_Norm.f32")
    yprd = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
    n_blk = (len(xin) // 2) // 512
    # Compute energy-weighted error per 32-block (~0.34s) chunk!
    tot_err = 0.0
    tot_sig = 0.0
    chunks = []
    for c in range(0, n_blk, 32):
        ce = 0.0; cs = 0.0; max_dl = 0.0; worst_b = c; worst_lr = 0.0; worst_lp = 0.0
        for b in range(c, min(n_blk, c + 32)):
            s0 = b * 512 * 2; s1 = (b + 1) * 512 * 2
            be = 0.0; bs = 0.0
            for j in range(s0, s1):
                d = yprd[j] - yref[j]
                be += d * d
                bs += yref[j] * yref[j]
            ce += be; cs += bs
            Lr = get_L_blk(xin, yref, b)
            Lp = get_L_blk(xin, yprd, b)
            if Lr is not None and Lp is not None and abs(Lr - Lp) > abs(max_dl):
                max_dl = Lr - Lp; worst_b = b; worst_lr = Lr; worst_lp = Lp
        tot_err += ce; tot_sig += cs
        chunks.append((ce, c, min(n_blk, c+32)-1, max_dl, worst_b, worst_lr, worst_lp))
    chunks.sort(reverse=True)
    snr = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30))
    print(f"\n=== {clip} (SNR={snr:.2f} dB) — TOP 6 ERROR ENERGY CHUNKS ===")
    for ce, b0, b1, mdl, wb, wlr, wlp in chunks[:6]:
        pct = 100.0 * ce / max(tot_err, 1e-30)
        print(f"  b={b0:4d}..{b1:4d} ({b0*512/SR:5.2f}..{b1*512/SR:5.2f}s): {pct:5.1f}% of total err | worst@b={wb:4d}: ref={wlr:7.3f} prd={wlp:7.3f} dL={mdl:+6.3f}")
