import math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def trace_clip(clip, b_start, b_end, step_b=8):
    pf64, p512, L_ref, blk_energy = m.CACHE[clip]
    n_blk = len(p512)
    L_det1 = -18.0; tau1 = 64.0; a_ad = math.exp(-64.0 / (SR * 0.64)); dt64 = 64.0 / SR
    p_init_b2 = 10.0 ** ((-18.0 + 1.5) / 10.0)
    med_win = [p_init_b2] * 97; med_pos = 0; a512 = math.exp(-512.0 / (SR * 0.030))
    p_med = p_init_b2; L_det2 = -18.0; c_b2 = 1.0 - math.exp(-512.0 / (SR * 2.31))
    NB = 321; hist_w = [0.0]*NB; hist_p = [0.0]*NB
    def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
    b3_off = 0.691
    p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
    bi0 = l2bin(-18.0); hist_w[bi0] = 14.0; hist_p[bi0] = 14.0 * p_init_b3
    det3_win = [0.0]*9; det3_wpos = 0; det3_cnt = 0
    p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * 1.0))
    L_det3 = -120.0; L_d3_track = -18.0
    p4k_pipe = [0.0]*4
    sil_cnt = 0; act_cnt = 0; was_sil = False; min_gap_L = 0.0
    acc4k = 0.0

    print(f"\n=== TRACE {clip} b={b_start}..{b_end} ===")
    prev_Lr = None
    for b in range(n_blk):
        for s in range(8):
            idx64 = b*8 + s
            if idx64 < len(pf64):
                L_f1 = 10.0*math.log10(max(pf64[idx64], 1e-12)) - 1.0
                L_f8 = L_f1 - 7.0
                if L_f8 > -70.0: tau1 = a_ad*tau1 + (1.0-a_ad)*0.064
                if L_f8 >= L_det1: L_det1 = L_f8
                elif L_f1 < L_det1: L_det1 += (1.0 - math.exp(-dt64/tau1))*(L_f1 - L_det1)

        ev = ""
        L_raw = -120.0; Lm = -120.0; L_gate_ref = -120.0; L_I = -120.0; L_dn_flr = -120.0; L_up_cap = -120.0
        if b > 0 and (b % 8) == 0:
            p4_raw = acc4k / 8.0; acc4k = 0.0
            p4k_pipe.append(p4_raw); p4 = p4k_pipe.pop(0)
            det3_win[det3_wpos] = p4; det3_wpos = (det3_wpos + 1) % 9; det3_cnt += 1
            pm = sum(det3_win) / 9.0
            Lm = 10.0*math.log10(max(pm, 1e-18)) - b3_off
            L_raw = 10.0*math.log10(max(p4_raw, 1e-18)) - b3_off
            p_gate = a_gate*p_gate + (1.0-a_gate)*p4_raw
            L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off
            L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - 2.0
            L_dn_flr = 10.0*math.log10(max(p4_raw, 1e-18)) - 1.0
            if L_raw > -70.0 and Lm > -70.0:
                for j in range(NB):
                    if hist_w[j] > 0.0: hist_w[j] *= 0.980; hist_p[j] *= 0.980
                bi = l2bin(Lm); hist_w[bi] += 1.0; hist_p[bi] += pm
                b_min = l2bin(L_gate_ref - 18.0)
                wg = sum(hist_w[b_min:]); pg = sum(hist_p[b_min:])
                if wg > 1e-9:
                    L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                    if L_I > L_d3_track and L_up_cap > L_d3_track:
                        L_d3_track = min(L_I, L_up_cap); ev += "UP "
                    elif L_I < L_d3_track and L_dn_flr < L_d3_track:
                        L_d3_track = max(L_I, L_dn_flr); ev += "DN "
                    if det3_cnt >= 10: L_det3 = L_d3_track

        p5 = p512[b]; acc4k += p5
        L_cur_ref = max(L_det1, L_det2, L_det3)
        L_blk = 10.0*math.log10(max(p5, 1e-18)) - b3_off
        in_gap = (L_blk < L_cur_ref - 25.0)
        if in_gap and not (was_sil and L_blk > min_gap_L + 3.0 and L_blk > L_cur_ref - 38.0):
            sil_cnt += 1; act_cnt = 0
            if sil_cnt == 1 or L_blk < min_gap_L: min_gap_L = L_blk
            if sil_cnt >= 17: was_sil = True
        else:
            if was_sil and L_blk > L_cur_ref - 38.0 and L_blk > -70.0:
                act_cnt += 1
                if act_cnt == 3:
                    if L_blk < L_cur_ref - 10.0:
                        ev += "DROP-1.5 "
                        L_d3_track -= 1.5
                        if L_det3 > -100.0: L_det3 = L_d3_track
                        if L_det1 > L_d3_track: L_det1 = L_d3_track
                        if L_det2 > L_d3_track: L_det2 = L_d3_track
                        shift_bins = 6; scale_p = 10.0**(-0.15)
                        new_w = [0.0]*NB; new_p = [0.0]*NB
                        for j in range(NB):
                            if hist_w[j] > 0.0:
                                nj = max(0, j - shift_bins)
                                new_w[nj] += hist_w[j]; new_p[nj] += hist_p[j]*scale_p
                        hist_w, hist_p = new_w, new_p
                    was_sil = False; sil_cnt = 0; act_cnt = 0
            elif not in_gap:
                was_sil = False; sil_cnt = 0; act_cnt = 0

        med_win[med_pos] = p5; med_pos = (med_pos + 1) % 97
        p_m_in = sorted(med_win)[48]
        p_med = a512*p_med + (1.0-a512)*p_m_in
        L_m1 = 10.0*math.log10(max(p_med, 1e-12)) - 1.5
        L_m5 = L_m1 - 3.5
        if L_m5 >= L_det2: L_det2 = L_m5
        elif L_m1 < L_det2: L_det2 += c_b2*(L_m1 - L_det2)

        L_eff = max(L_det1, L_det2, L_det3)
        Lr = L_ref[b]
        if b_start <= b <= b_end and (b % step_b == 0 or (Lr is not None and prev_Lr is not None and abs(Lr - prev_Lr) > 0.15) or ev):
            Lr_s = f"{Lr:7.3f}" if Lr is not None else "   None"
            dLr = f"{Lr - prev_Lr:+6.3f}" if (Lr is not None and prev_Lr is not None) else "   ---"
            print(f"b={b:4d}({b*512/SR:5.2f}s) blk={L_blk:6.1f} ref={Lr_s}({dLr}) eff={L_eff:7.3f} | D1={L_det1:6.2f} D2={L_det2:6.2f} D3={L_det3:6.2f} | raw={L_raw:6.1f} Lm={Lm:6.1f} gRef={L_gate_ref:6.1f} LI={L_I:6.2f} sil={sil_cnt:2d}{'W' if was_sil else ' '} {ev}")
        if Lr is not None: prev_Lr = Lr

trace_clip("system_sounds", 640, 1180, step_b=8)
trace_clip("music_synth", 450, 950, step_b=16)
