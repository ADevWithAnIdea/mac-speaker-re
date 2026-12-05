import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from exp29_benchmark_v1 import eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80

dc = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def filter_biquad(xs, b, a):
    out_arr = [0.0] * len(xs)
    z1 = z2 = 0.0
    b0, b1, b2 = b; _, a1, a2 = a
    for i, xi in enumerate(xs):
        o = b0 * xi + z1
        z1 = b1 * xi - a1 * o + z2
        z2 = b2 * xi - a2 * o
        out_arr[i] = o
    return out_arr

def inspect_clip(clip, b_ranges):
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=512)
    wL = filter_biquad(filter_biquad([xin[2*i] for i in range(n_f)], B1_BS, A1_BS), B_HP80, A_HP80)
    wR = filter_biquad(filter_biquad([xin[2*i+1] for i in range(n_f)], B1_BS, A1_BS), B_HP80, A_HP80)

    n_blk = n_f // 512
    L_ora = []
    for b in range(n_blk):
        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return yref[2*n] / xl
            if abs(xr) > 5e-4: return yref[2*n+1] / xr
            return (y_dc[2*n+1] - yref[2*n+1]) / dc
        us = [(get_g(b*512+off) + a1_200*get_g(b*512+off-1))/(2.0*b0_200) for off in range(504, 512) if b*512+off >= 145]
        us.sort()
        L_ora.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))) if us else -18.0)

    print(f"\n=== {clip} ===")
    for b0, b1 in b_ranges:
        for b in range(b0, min(b1, n_blk)):
            p_blk = sum(wL[i]*wL[i] + wR[i]*wR[i] for i in range(b*512, (b+1)*512)) / 512.0
            L_blk = 10.0 * math.log10(p_blk + 1e-18) - 0.691
            dL = L_ora[b] - L_ora[b-1] if b > 0 else 0.0
            print(f"  b={b:4d} (m8={b%8}, {(b+1)*512/SR:5.2f}s): L_blk={L_blk:+6.1f} | L_ora={L_ora[b]:+9.5f} dL={dL:+9.5f}")

inspect_clip("speech", [(410, 455)])
inspect_clip("stepped_pink", [(90, 140), (195, 235)])
inspect_clip("music_synth", [(45, 70), (200, 230)])
