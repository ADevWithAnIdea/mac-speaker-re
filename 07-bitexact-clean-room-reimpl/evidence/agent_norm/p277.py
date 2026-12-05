"""p277: Diagnose 3 real-track outliers (music_synth, system_sounds, speech bs=256) + B3 rise-unlock freeze."""
import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_db_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = 0.0
        den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        if den > 1e-14:
            g = num / den
            out.append(20.0 * math.log10(max(g, 1e-12)))
        else:
            out.append(float("nan"))
    return out

def inspect_clip(clip: str, bs: int):
    print(f"\n================ {clip} (bs={bs}) ================")
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32") if bs == 512 else oracle.run_box("Norm", xin, 2, block_size=bs)
    prd = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, bs)
    res = oracle.compare_f32(ref, prd)
    print(f"Overall: SNR={res['snr_db']:.2f} dB, max_abs={res['max_abs']:.4e}")

    # Find top 10 worst blocks by sample error
    n_blk = (len(xin) // 2) // bs
    blk_errs = []
    for b in range(n_blk):
        s0, s1 = b * bs, (b + 1) * bs
        e2 = 0.0
        mx = 0.0
        for i in range(2 * s0, 2 * s1):
            d = abs(ref[i] - prd[i])
            e2 += d * d
            if d > mx: mx = d
        blk_errs.append((e2, mx, b))
    blk_errs.sort(reverse=True)
    tot_e2 = sum(e for e, _, _ in blk_errs)
    g_ref = gain_db_by_block(ref, xin, bs)
    g_prd = gain_db_by_block(prd, xin, bs)
    print("Top 12 worst blocks (by energy):")
    for e2, mx, b in blk_errs[:12]:
        k4 = (b * bs) / 4096.0
        gr, gp = g_ref[b], g_prd[b]
        dg = gp - gr if (not math.isnan(gr) and not math.isnan(gp)) else float("nan")
        print(f"  b={b:4d} (k4={k4:6.2f}, t={b*bs/SR:6.3f}s): share={100*e2/tot_e2:5.2f}%, max_abs={mx:.3e}, G_ref={gr:7.4f}, G_prd={gp:7.4f}, dG={dg:+8.5f} dB")

    # Zoom around worst block
    b_worst = blk_errs[0][2]
    print(f"Zoom around worst block b={b_worst} (t={b_worst*bs/SR:.3f}s):")
    for b in range(max(0, b_worst - 12), min(n_blk, b_worst + 13)):
        gr, gp = g_ref[b], g_prd[b]
        dg = gp - gr if (not math.isnan(gr) and not math.isnan(gp)) else float("nan")
        # input RMS of block
        s0, s1 = b * bs, (b + 1) * bs
        px = sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(s0, s1)) / bs
        lx = 10.0 * math.log10(max(px, 1e-18))
        mark = " <--" if b == b_worst else ""
        print(f"  b={b:4d} (s={b*bs:7d}, %4096={(b*bs)%4096:4d}): L_in={lx:7.2f}, G_ref={gr:8.5f}, G_prd={gp:8.5f}, dG={dg:+8.5f}{mark}")

for clip, bs in [("music_synth", 512), ("system_sounds", 512), ("speech", 512), ("speech", 256), ("stepped_pink", 512), ("step_transients", 512)]:
    inspect_clip(clip, bs)
