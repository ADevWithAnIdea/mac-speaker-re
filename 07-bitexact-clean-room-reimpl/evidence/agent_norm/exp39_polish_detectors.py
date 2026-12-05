import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp
from exp38_median_fed_det3 import DATA, CLIPS, eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80, lib10, LsmBiquad

def sim_v6(p64_list, dw=8, tau3_up=1.35, tau3_dn=2.25, init_w=12.0,
           td1_init=12.0, td1_min=0.20, td1_adapt=0.45, hold_d1=38,
           use_400ms_gate_rel=35.0, use_med_cap=False):
    n_blk = len(p64_list) // 8
    exp_reset = -18.0
    alpha64 = math.exp(-64.0 / (SR * 0.030))
    alpha512 = math.exp(-512.0 / (SR * 0.030))

    p_fast = 0.0; L_det1 = exp_reset; det1_hold = 376; det1_tau = td1_init
    med_win = [0.0] * 98; med_pos = 0; p_med = 0.0; L_det2 = exp_reset

    w_win = [0.0] * dw; w_pos = 0; w_cnt = 0
    dec_up = math.exp(-4096.0 / (SR * tau3_up))
    dec_dn = math.exp(-4096.0 / (SR * tau3_dn))
    p_init = 10.0 ** ((exp_reset + 0.691) / 10.0)
    p_sum = init_w * p_init; w_sum = init_w
    L_det3 = exp_reset
    acc4096 = 0.0; cnt4096 = 0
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
                L_det1 = L_f6; det1_hold = hold_d1; det1_tau = td1_init
            else:
                if det1_hold > 0: det1_hold -= 1
                else:
                    if L_f6 > -110.0:
                        a_t = math.exp(-64.0 / (SR * td1_adapt))
                        det1_tau = a_t * det1_tau + (1.0 - a_t) * td1_min
                    c_rel = 1.0 - math.exp(-64.0 / (SR * det1_tau))
                    L_det1 = L_det1 + c_rel * (max(L_f6, -120.0) - L_det1)
        p512 /= 8.0
        L_blk = 10.0 * math.log10(max(p512, 1e-18)) - 0.691

        if L_blk < -65.0:
            sil_cnt += 1; act_cnt = 0
            if sil_cnt >= 26: was_sil = True
        else:
            act_cnt += 1
            if was_sil and act_cnt == 3:
                if L_blk < L_det3 - 6.0:
                    drop = min(1.5, max(0.0, (L_det3 - L_blk) * 0.5))
                    L_det3 -= drop
                    L_det1 = min(L_det1, L_det3)
                    L_det2 = min(L_det2, L_det3)
                    p_new = 10.0 ** ((L_det3 + 0.691) / 10.0)
                    w_sum = min(w_sum, init_w)
                    p_sum = w_sum * p_new
                was_sil = False
            if act_cnt >= 3: sil_cnt = 0

        med_win[med_pos] = p512
        med_pos = (med_pos + 1) % len(med_win)
        s_med = sorted(med_win)
        p_m_in = s_med[len(s_med) // 2]
        p_med = alpha512 * p_med + (1.0 - alpha512) * p_m_in
        L_m3 = 10.0 * math.log10(max(p_med, 1e-12)) - 4.941
        if L_m3 >= L_det2: L_det2 = L_m3
        elif b >= 46:
            c2 = 1.0 - math.exp(-512.0 / (SR * 2.35))
            L_det2 = L_det2 + c2 * (max(L_m3, -120.0) - L_det2)

        acc4096 += p512
        cnt4096 += 1
        if cnt4096 == 8:
            p4096 = acc4096 / 8.0
            acc4096 = 0.0; cnt4096 = 0
            w_win[w_pos] = p4096; w_pos = (w_pos + 1) % dw; w_cnt += 1
            # Optionally trim top outlier block in w_win (robust against 70ms chimes!)
            if use_med_cap and dw >= 4:
                sw = sorted(w_win)
                p_m = sum(sw[:-1]) / (dw - 1)
            else:
                p_m = sum(w_win) / dw
            L_m = 10.0 * math.log10(max(p_m, 1e-18)) - 0.691
            if L_m > -70.0 and L_m > L_det3 - use_400ms_gate_rel:
                cur_p = p_sum / w_sum
                dec = dec_up if p_m >= cur_p else dec_dn
                p_sum = p_sum * dec + p_m
                w_sum = w_sum * dec + 1.0
                L_I = 10.0 * math.log10(max(p_sum / w_sum, 1e-18)) - 0.691
                if w_cnt >= 12 and L_I - 1.25 > L_det3: L_det3 = L_I - 1.25
                elif L_I + 0.75 < L_det3: L_det3 = L_I + 0.75
        L_out.append(max(L_det1, L_det2, L_det3))
    return L_out

rows = []
for dw in [6, 8, 10]:
    for tup in [1.0, 1.35, 1.8]:
        for tdn in [2.0, 2.25, 2.75]:
            for cap in [False, True]:
                parts = []; tot = 0.0
                for c in CLIPS:
                    _, _, p64, Lora = DATA[c]
                    Lp = sim_v6(p64, dw=dw, tau3_up=tup, tau3_dn=tdn, use_med_cap=cap)
                    mae = sum(abs(a - b) for a, b in zip(Lp, Lora)) / len(Lora)
                    tot += mae
                    parts.append(f"{c[:5]}:{mae:.3f}")
                rows.append((tot/5.0, f"dw={dw:2d} tup={tup:4.2f} tdn={tdn:4.2f} cap={int(cap)} | avg={tot/5:.3f} | " + " ".join(parts)))
rows.sort()
print("=== Top 12 configs ===")
for _, s in rows[:12]:
    print(" ", s)
