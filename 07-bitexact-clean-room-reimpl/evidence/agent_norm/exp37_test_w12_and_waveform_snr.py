import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp
from exp33_model_v2 import eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80, lib10, LsmBiquad

# Self-contained precompute (no noisy prints on import)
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

def precompute_clip(clip):
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=512)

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

def sim_v4(p64_list, win_n=12, tau3_up=2.25, tau3_dn=2.25, init_w=12.0, gate_rel=35.0,
           gate_abs=-70.0, use_win_fill=True, drop15_scale=True):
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

    w_win = [0.0] * win_n
    w_pos = 0
    w_cnt = 0
    dec_up = math.exp(-4096.0 / (SR * tau3_up))
    dec_dn = math.exp(-4096.0 / (SR * tau3_dn))
    p_init = 10.0 ** ((exp_reset + 0.691) / 10.0)
    p_sum = init_w * p_init
    w_sum = init_w
    L_det3 = exp_reset

    acc4096 = 0.0
    cnt4096 = 0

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
                    if drop15_scale:
                        p_new = 10.0 ** ((L_det3 + 0.691) / 10.0)
                        w_sum = min(w_sum, init_w)
                        p_sum = w_sum * p_new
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
                c2 = 1.0 - math.exp(-512.0 / (SR * 2.35))
                L_det2 = L_det2 + c2 * (max(L_m3, -120.0) - L_det2)

        # Branch 3 (12 * 4096 = 1.024 s sliding window!)
        acc4096 += p512
        cnt4096 += 1
        if cnt4096 == 8:
            p4096 = acc4096 / 8.0
            acc4096 = 0.0; cnt4096 = 0
            w_win[w_pos] = p4096
            w_pos = (w_pos + 1) % win_n
            w_cnt += 1
            p_m = sum(w_win) / win_n
            L_m = 10.0 * math.log10(max(p_m, 1e-18)) - 0.691
            if (not use_win_fill or w_cnt >= win_n) and L_m > gate_abs and L_m > L_det3 - gate_rel:
                dec = dec_up if p_m >= (p_sum / w_sum) else dec_dn
                p_sum = p_sum * dec + p_m
                w_sum = w_sum * dec + 1.0
                L_I = 10.0 * math.log10(max(p_sum / w_sum, 1e-18)) - 0.691
                if L_I - 1.25 > L_det3:
                    L_det3 = L_I - 1.25
                elif L_I + 0.75 < L_det3:
                    L_det3 = L_I + 0.75
        L_out.append(max(L_det1, L_det2, L_det3))
    return L_out

print("=== Testing win_n = 8, 10, 12, 14, 16 with tau3_up / tau3_dn ===")
for win_n in [8, 10, 12, 14, 16]:
    for tau3 in [1.5, 2.0, 2.25, 3.0]:
        parts = []
        tot = 0.0
        for c in CLIPS:
            _, _, p64, Lora = DATA[c]
            Lp = sim_v4(p64, win_n=win_n, tau3_up=tau3, tau3_dn=tau3)
            mae = sum(abs(a - b) for a, b in zip(Lp, Lora)) / len(Lora)
            tot += mae
            parts.append(f"{c[:5]}:{mae:.3f}")
        print(f"  w={win_n:2d} tau3={tau3:4.2f} | avg={tot/5:.3f} | " + " ".join(parts))

# Print detailed trace of best config on system_sounds!
print("\n=== Detailed trace on system_sounds (w=12, tau3=2.0) ===")
_, _, p64, Lora = DATA["system_sounds"]
Lp = sim_v4(p64, win_n=12, tau3_up=2.0, tau3_dn=2.0)
for b in range(0, len(Lora), 60):
    print(f"  b={b:4d} ({b*512/SR:5.2f}s): ora={Lora[b]:+7.2f} pred={Lp[b]:+7.2f} err={Lp[b]-Lora[b]:+6.2f}")
