import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp
from exp33_model_v2 import eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80, lib10, LsmBiquad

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

# Pre-extract clean L_ora and per-64-sample K-weighted power for all 5 clips so we can iterate 100x faster!
def precompute_clip(clip):
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=512)

    # Filter with exact 3-tier TDF-II
    sc1L = LsmBiquad(); sc1R = LsmBiquad()
    sc2L = LsmBiquad(); sc2R = LsmBiquad()
    for bq in (sc1L, sc1R):
        lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B1_BS[0], B1_BS[1], B1_BS[2], A1_BS[1], A1_BS[2])])
    for bq in (sc2L, sc2R):
        lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B_HP80[0], B_HP80[1], B_HP80[2], A_HP80[1], A_HP80[2])])

    n_blk = n_f // 512
    p64_list = []
    L_ora = []
    for b in range(n_blk):
        xL = (ctypes.c_float * 512)(*(xin[2*(b*512+i)] for i in range(512)))
        xR = (ctypes.c_float * 512)(*(xin[2*(b*512+i)+1] for i in range(512)))
        tL = (ctypes.c_float * 512)(); tR = (ctypes.c_float * 512)()
        wL = (ctypes.c_float * 512)(); wR = (ctypes.c_float * 512)()
        lib10.lsm_biquad_process_block(ctypes.byref(sc1L), xL, tL, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc1R), xR, tR, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc2L), tL, wL, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc2R), tR, wR, 512)
        for sb in range(8):
            s = sum(wL[sb*64+i]*wL[sb*64+i] + wR[sb*64+i]*wR[sb*64+i] for i in range(64)) / 64.0
            p64_list.append(s)

        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return yref[2*n] / xl
            if abs(xr) > 5e-4: return yref[2*n+1] / xr
            return (y_dc[2*n+1] - yref[2*n+1]) / dc
        us = [(get_g(b*512+off) + a1_200*get_g(b*512+off-1))/(2.0*b0_200) for off in range(504, 512) if b*512+off >= 145]
        us.sort()
        L_ora.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))) if us else -18.0)
    return xin, yref, p64_list, L_ora

CLIPS = ["speech", "music_synth", "system_sounds", "step_transients", "stepped_pink"]
DATA = {c: precompute_clip(c) for c in CLIPS}

# Test leaky histogram (ITU-R BS.1770 0.5 dB bins from -70 to +6 dB, exponential forgetting!)
def sim_detector(p64_list, tau_hist=6.0, rel_gate_db=10.0, init_w=16.0, use_leaky_hist=True, drop15=True, tau_det2_rel=2.35):
    n_blk = len(p64_list) // 8
    exp_reset = -18.0
    alpha64 = math.exp(-64.0 / (SR * 0.030))
    alpha512 = math.exp(-512.0 / (SR * 0.030))

    p_fast = 0.0
    L_det1 = exp_reset
    det1_hold = 376
    det1_tau = 40.0

    med_win = [0.0] * 98
    med_pos = 0
    p_med = 0.0
    L_det2 = exp_reset

    # Leaky histogram on 0.5 dB grid from -70 to +10 (161 bins)
    n_bins = 161
    bin_p = [10.0 ** ((-70.0 + 0.5 * i + 0.691) / 10.0) for i in range(n_bins)]
    hist = [0.0] * n_bins
    init_bin = int(round((exp_reset - (-70.0)) * 2))
    hist[init_bin] = init_w
    decay_hist = math.exp(-4096.0 / (SR * tau_hist))

    # Also simple leaky power for comparison
    p_init = 10.0 ** ((exp_reset + 0.691) / 10.0)
    p_sum = init_w * p_init
    w_sum = init_w

    L_det3 = exp_reset
    acc4096 = 0.0
    cnt4096 = 0
    n_4096_active = 0

    sil_cnt = 0; act_cnt = 0; was_sil = False

    L_out = []
    for b in range(n_blk):
        p512 = 0.0
        for sb in range(8):
            p64 = p64_list[b*8 + sb]
            p512 += p64
            p_fast = alpha64 * p_fast + (1.0 - alpha64) * p64
            L_f6 = 10.0 * math.log10(max(p_fast, 1e-12)) - 7.941
            if L_f6 >= L_det1:
                L_det1 = L_f6
                det1_hold = 38
                det1_tau = 40.0
            else:
                if det1_hold > 0:
                    det1_hold -= 1
                else:
                    if L_f6 > -110.0:
                        a_t = math.exp(-64.0 / (SR * 0.625))
                        det1_tau = a_t * det1_tau + (1.0 - a_t) * 0.50
                    c_rel = 1.0 - math.exp(-64.0 / (SR * det1_tau))
                    L_det1 = L_det1 + c_rel * (max(L_f6, -120.0) - L_det1)
        p512 /= 8.0
        L_blk = 10.0 * math.log10(max(p512, 1e-18)) - 0.691

        if drop15:
            if L_blk < -65.0:
                sil_cnt += 1
                act_cnt = 0
                if sil_cnt >= 26: was_sil = True
            else:
                act_cnt += 1
                if was_sil and act_cnt == 3:
                    if L_blk < L_det3 - 6.0:
                        drop = min(1.5, max(0.0, (L_det3 - L_blk) * 0.5))
                        L_det3 -= drop
                        L_det1 = min(L_det1, L_det3)
                        L_det2 = min(L_det2, L_det3)
                        # Also shift histogram or decay it slightly on scene change!
                        if use_leaky_hist:
                            # reset/shift hist down? Let's test without first
                            pass
                    was_sil = False
                if act_cnt >= 3: sil_cnt = 0

        # Branch 2
        med_win[med_pos] = p512
        med_pos = (med_pos + 1) % len(med_win)
        p_m_in = sorted(med_win)[len(med_win) // 2]
        p_med = alpha512 * p_med + (1.0 - alpha512) * p_m_in
        L_m3 = 10.0 * math.log10(max(p_med, 1e-12)) - 4.941
        if L_m3 >= L_det2:
            L_det2 = L_m3
        else:
            if b >= 46:
                c2 = 1.0 - math.exp(-512.0 / (SR * tau_det2_rel))
                L_det2 = L_det2 + c2 * (max(L_m3, -120.0) - L_det2)

        # Branch 3
        acc4096 += p512
        cnt4096 += 1
        if cnt4096 == 8:
            p4096 = acc4096 / 8.0
            acc4096 = 0.0; cnt4096 = 0
            L4 = 10.0 * math.log10(max(p4096, 1e-18)) - 0.691
            if L4 > -70.0 and L4 > L_det3 - 35.0:
                n_4096_active += 1
                if use_leaky_hist:
                    for i in range(n_bins): hist[i] *= decay_hist
                    bi = max(0, min(n_bins - 1, int(round((L4 - (-70.0)) * 2))))
                    hist[bi] += 1.0
                    wt = sum(hist)
                    p_ung = sum(hist[i] * bin_p[i] for i in range(n_bins)) / wt
                    L_ung = 10.0 * math.log10(max(p_ung, 1e-18)) - 0.691
                    if rel_gate_db < 90:
                        min_b = max(0, int(math.floor((L_ung - rel_gate_db - (-70.0)) * 2)))
                        wg = sum(hist[min_b:])
                        p_gat = sum(hist[i] * bin_p[i] for i in range(min_b, n_bins)) / wg if wg > 1e-12 else p_ung
                    else:
                        p_gat = p_ung
                    L_I = 10.0 * math.log10(max(p_gat, 1e-18)) - 0.691
                else:
                    p_sum = p_sum * decay_hist + p4096
                    w_sum = w_sum * decay_hist + 1.0
                    L_I = 10.0 * math.log10(max(p_sum / w_sum, 1e-18)) - 0.691

                if n_4096_active >= 12 or L_I + 0.75 < L_det3:
                    if L_I - 1.25 > L_det3:
                        L_det3 = L_I - 1.25
                    elif L_I + 0.75 < L_det3:
                        L_det3 = L_I + 0.75
        L_out.append(max(L_det1, L_det2, L_det3))
    return L_out

def eval_L(cfg_name, **kw):
    tot = 0.0
    parts = []
    for c in CLIPS:
        _, _, p64, Lora = DATA[c]
        Lp = sim_detector(p64, **kw)
        mae = sum(abs(a - b) for a, b in zip(Lp, Lora)) / len(Lora)
        tot += mae
        parts.append(f"{c[:5]}:{mae:.3f}")
    print(f"  {cfg_name:34s} | avg={tot/len(CLIPS):.3f} dB | " + " ".join(parts))

print("=== Sweeping leaky histogram vs leaky power for Det 3 ===")
for use_h in [False, True]:
    for tau in [2.25, 4.0, 6.0, 10.0]:
        for rg in [10.0, 99.0] if use_h else [99.0]:
            eval_L(f"hist={int(use_h)} tau={tau:4.2f} rg={rg:4.1f}", tau_hist=tau, rel_gate_db=rg, use_leaky_hist=use_h)
