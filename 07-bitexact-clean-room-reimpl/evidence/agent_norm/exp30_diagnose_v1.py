import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp
from exp29_benchmark_v1 import NormProtoV1, eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80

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

def get_L_series(xin, y, y_dc=None, bs=512):
    n_f = len(xin) // 2
    n_blk = n_f // bs
    Ls = []
    for b in range(n_blk):
        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return y[2*n] / xl
            if abs(xr) > 5e-4: return y[2*n+1] / xr
            if y_dc is not None: return (y_dc[2*n+1] - y[2*n+1]) / dc
            return float("nan")
        us = []
        for off in range(bs - 8, bs):
            n = b * bs + off
            if n >= 145:
                g1 = get_g(n); g0 = get_g(n - 1)
                if not (math.isnan(g1) or math.isnan(g0)):
                    us.append((g1 + a1_200 * g0) / (2.0 * b0_200))
        if not us: Ls.append(float("nan"))
        else:
            us.sort()
            Ls.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))))
    return Ls

for clip in ["speech", "music_synth", "system_sounds", "step_transients", "stepped_pink"]:
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=512)

    proc = NormProtoV1()
    # Record internal branch states per block!
    L_pred_hist = []
    d1_hist = []; d2_hist = []; d3_hist = []
    n_blk = n_f // 512
    # Run block by block
    ypred = array.array("f")
    for b in range(n_blk):
        chunk = xin[2*b*512 : 2*(b+1)*512]
        ypred.extend(proc.process(chunk, block_size=512))
        L_pred_hist.append(proc.L_eff)
        d1_hist.append(proc.L_det1)
        d2_hist.append(proc.L_det2)
        d3_hist.append(proc.L_det3)
    L_ora = get_L_series(xin, yref, y_dc, bs=512)

    errs = [(abs(L_pred_hist[b] - L_ora[b]), b) for b in range(n_blk) if not math.isnan(L_ora[b])]
    mean_err = sum(e for e, _ in errs) / len(errs)
    max_err, max_b = max(errs)
    print(f"\n=== {clip}: mean |L_err| = {mean_err:.3f} dB, max = {max_err:.3f} dB @ b={max_b} ({max_b*512/SR:.2f}s) ===")
    step = max(1, n_blk // 18)
    for b in range(0, n_blk, step):
        print(f"  b={b:4d} ({b*512/SR:5.2f}s): ora={L_ora[b]:+7.2f} pred={L_pred_hist[b]:+7.2f} (err={L_pred_hist[b]-L_ora[b]:+6.2f}) | d1={d1_hist[b]:+6.2f} d2={d2_hist[b]:+6.2f} d3={d3_hist[b]:+6.2f}")
