import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp
from exp33_model_v2 import eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80, lib10, LsmBiquad
from exp34_diagnose_v2_and_test_v3 import DATA, CLIPS

def sim_v3(p64_list, win400_n=5, tau_det3=3.0, init_w=12.0, gate_abs=-70.0, gate_rel=35.0,
           tau_det1_init=40.0, tau_det1_min=0.5, tau_det1_adapt=0.625, hold_det1=38,
           use_geom_or_pow="pow", drop15_reset_w=True):
    n_blk = len(p64_list) // 8
    exp_reset = -18.0
    alpha64 = math.exp(-64.0 / (SR * 0.030))
    alpha512 = math.exp(-512.0 / (SR * 0.030))

    p_fast = 0.0
    L_det1 = exp_reset
    det1_hold = 376
    det1_tau = tau_det1_init

    med_win = [0.0] * 98
    med_pos = 0
    p_med = 0.0
    L_det2 = exp_reset

    # 400 ms sliding window of 4096-sample blocks (5 * 4096 = 20480 = 426.7 ms, or 4 * 4096 = 16384 = 341.3 ms, or 6 * 4096 = 24576 = 512 ms)
    w400 = [0.0] * win400_n
    w400_pos = 0
    decay3 = math.exp(-4096.0 / (SR * tau_det3))
    p_init = 10.0 ** ((exp_reset + 0.691) / 10.0)
    p_sum = init_w * p_init
    w_sum = init_w
    L_det3 = exp_reset

    acc4096 = 0.0
    cnt4096 = 0
    n_active = 0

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
                det1_hold = hold_det1
                det1_tau = tau_det1_init
            else:
                if det1_hold > 0:
                    det1_hold -= 1
                else:
                    if L_f6 > -110.0:
                        a_t = math.exp(-64.0 / (SR * tau_det1_adapt))
                        det1_tau = a_t * det1_tau + (1.0 - a_t) * tau_det1_min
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
                    if drop15_reset_w:
                        # Scale p_sum down to match L_det3!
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

        # Branch 3 (400 ms sliding window updated every 4096 samples)
        acc4096 += p512
        cnt4096 += 1
        if cnt4096 == 8:
            p4096 = acc4096 / 8.0
            acc4096 = 0.0; cnt4096 = 0
            w400[w400_pos] = p4096
            w400_pos = (w400_pos + 1) % win400_n
            p_m400 = sum(w400) / win400_n
            L_m400 = 10.0 * math.log10(max(p_m400, 1e-18)) - 0.691
            if L_m400 > gate_abs and L_m400 > L_det3 - gate_rel:
                n_active += 1
                if use_geom_or_pow == "pow":
                    p_sum = p_sum * decay3 + p_m400
                    w_sum = w_sum * decay3 + 1.0
                    L_I = 10.0 * math.log10(max(p_sum / w_sum, 1e-18)) - 0.691
                else:
                    # geometric (dB domain)
                    p_sum = p_sum * decay3 + L_m400
                    w_sum = w_sum * decay3 + 1.0
                    L_I = p_sum / w_sum
                if n_active >= 12 or L_I + 0.75 < L_det3:
                    if L_I - 1.25 > L_det3:
                        L_det3 = L_I - 1.25
                    elif L_I + 0.75 < L_det3:
                        L_det3 = L_I + 0.75
        L_out.append(max(L_det1, L_det2, L_det3))
    return L_out

print("=== Sweeping 400ms window & Det3 decay on all 5 clips ===")
for win_n in [4, 5, 6, 8]:
    for tau3 in [1.5, 2.25, 3.0, 5.0]:
        for mode in ["pow"]:
            parts = []
            tot = 0.0
            for c in CLIPS:
                _, _, p64, Lora = DATA[c]
                Lp = sim_v3(p64, win400_n=win_n, tau_det3=tau3, use_geom_or_pow=mode)
                mae = sum(abs(a - b) for a, b in zip(Lp, Lora)) / len(Lora)
                tot += mae
                parts.append(f"{c[:5]}:{mae:.3f}")
            print(f"  w={win_n} tau3={tau3:4.2f} {mode} | avg={tot/5:.3f} | " + " ".join(parts))
