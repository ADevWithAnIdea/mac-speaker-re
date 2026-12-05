import ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def eval_new_b2_b3(
    use_pf_b2=True, b2_win=95, b2_tau=2.3157,
    b3_mode="hist_plus_rel", hist_dec=0.960, W_init=8.0,
    b3_tau_rel=2.0, b3_tau_atk=0.0, rel_gate=22.0,
    fifo_len=0, guard_n=8, win_len=8, b3_delay=2
):
    snrs = {}
    for clip in m.CLIPS:
        pf64, p512, L_ref, blk_energy = m.CACHE[clip]
        n_blk = len(p512)

        L_det1 = -18.0; tau1 = 64.0; a_ad = math.exp(-64.0 / (SR * 0.64)); dt64 = 64.0 / SR

        p_init_b2 = 10.0 ** (-18.0 / 10.0)
        med_win = [p_init_b2] * b2_win; med_pos = 0
        a512 = math.exp(-512.0 / (SR * 0.030)); p_med = p_init_b2
        L_det2 = -18.0; c_b2 = 1.0 - math.exp(-512.0 / (SR * b2_tau))

        NB = 321; hist_w = [0.0]*NB; hist_p = [0.0]*NB
        def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
        b3_off = 0.691
        p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
        bi0 = l2bin(-18.0)
        fifo = []
        if fifo_len > 0:
            for _ in range(int(round(W_init))):
                fifo.append((bi0, p_init_b3))
                hist_w[bi0] += 1.0; hist_p[bi0] += p_init_b3
        else:
            hist_w[bi0] = W_init; hist_p[bi0] = W_init * p_init_b3

        det3_win = [0.0]*win_len; det3_wpos = 0; det3_cnt = 0
        p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * 1.0))
        L_det3 = -120.0; L_d3_track = -18.0; L_I = -18.0
        p4k_pipe = [0.0]*(b3_delay + 1)
        slide_buf = [0.0] * guard_n; slide_pos = 0
        c_b3_rel = (1.0 - math.exp(-4096.0 / (SR * b3_tau_rel))) if b3_tau_rel > 0 else 1.0
        c_b3_atk = (1.0 - math.exp(-4096.0 / (SR * b3_tau_atk))) if b3_tau_atk > 0 else 1.0

        sil_cnt = 0; act_cnt = 0; was_sil = False; min_gap_L = 0.0
        acc4k = 0.0
        sig_e = 0.0; err_e = 0.0; max_dL = 0.0

        for b in range(n_blk):
            # Sample p_fast at sample_idx % 512 == 0 (i.e. s == 0 -> pf64[b*8]!)
            pf_at_b0 = pf64[b*8] if (b*8) < len(pf64) else 0.0

            for s in range(8):
                idx64 = b*8 + s
                if idx64 < len(pf64):
                    L_f1 = 10.0*math.log10(max(pf64[idx64], 1e-12)) - 1.0
                    L_f8 = L_f1 - 7.0
                    if L_f8 > -70.0: tau1 = a_ad*tau1 + (1.0-a_ad)*0.064
                    if L_f8 >= L_det1: L_det1 = L_f8
                    elif L_f1 < L_det1: L_det1 += (1.0 - math.exp(-dt64/tau1))*(L_f1 - L_det1)

            if b > 0 and (b % 8) == 0:
                p4_raw = acc4k / 8.0; acc4k = 0.0
                p4k_pipe.append(p4_raw); p4 = p4k_pipe.pop(0)
                det3_win[det3_wpos] = p4; det3_wpos = (det3_wpos + 1) % win_len; det3_cnt += 1
                pm = sum(det3_win) / win_len
                Lm = 10.0*math.log10(max(pm, 1e-18)) - b3_off
                p_gate = a_gate*p_gate + (1.0-a_gate)*p4
                L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off

                if Lm > -70.0:
                    bi = l2bin(Lm)
                    if fifo_len > 0:
                        fifo.append((bi, pm)); hist_w[bi] += 1.0; hist_p[bi] += pm
                        if len(fifo) > fifo_len:
                            obi, opm = fifo.pop(0)
                            hist_w[obi] = max(0.0, hist_w[obi] - 1.0)
                            hist_p[obi] = max(0.0, hist_p[obi] - opm)
                    else:
                        for j in range(NB):
                            if hist_w[j] > 0.0: hist_w[j] *= hist_dec; hist_p[j] *= hist_dec
                        hist_w[bi] += 1.0; hist_p[bi] += pm
                    b_min = l2bin(L_gate_ref - rel_gate)
                    wg = sum(hist_w[b_min:]); pg = sum(hist_p[b_min:])
                    if wg > 1e-9:
                        L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                        L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - 2.0
                        if L_I > L_d3_track and L_up_cap > L_d3_track:
                            tgt = min(L_I, L_up_cap)
                            L_d3_track += c_b3_atk * (tgt - L_d3_track)
                        elif L_I < L_d3_track:
                            L_d3_track += c_b3_rel * (L_I - L_d3_track)
                        if det3_cnt >= 10: L_det3 = L_d3_track

            p5 = p512[b]; acc4k += p5

            slide_buf[slide_pos] = p5; slide_pos = (slide_pos + 1) % guard_n
            p_g = sum(slide_buf) / guard_n
            L_up_cap = 10.0*math.log10(max(p_g, 1e-18)) - 2.0
            if L_I > L_d3_track and L_up_cap > L_d3_track:
                tgt = min(L_I, L_up_cap)
                L_d3_track += c_b3_atk * (tgt - L_d3_track)
                if det3_cnt >= 10: L_det3 = L_d3_track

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
                            L_d3_track -= 1.5; L_I -= 1.5
                            if L_det3 > -100.0: L_det3 = L_d3_track
                            if L_det1 > L_d3_track: L_det1 = L_d3_track
                            if L_det2 > L_d3_track: L_det2 = L_d3_track
                            shift_bins = 6; scale_p = 10.0**(-0.15)
                            if fifo_len > 0:
                                fifo = [(max(0, j - shift_bins), pv * scale_p) for j, pv in fifo]
                                hist_w = [0.0]*NB; hist_p = [0.0]*NB
                                for j, pv in fifo: hist_w[j] += 1.0; hist_p[j] += pv
                            else:
                                new_w = [0.0]*NB; new_p = [0.0]*NB
                                for j in range(NB):
                                    if hist_w[j] > 0.0:
                                        nj = max(0, j - shift_bins)
                                        new_w[nj] += hist_w[j]; new_p[nj] += hist_p[j]*scale_p
                                hist_w, hist_p = new_w, new_p
                        was_sil = False; sil_cnt = 0; act_cnt = 0
                elif not in_gap:
                    was_sil = False; sil_cnt = 0; act_cnt = 0

            # Branch 2
            if use_pf_b2:
                med_win[med_pos] = pf_at_b0; med_pos = (med_pos + 1) % b2_win
                pm2 = sorted(med_win)[b2_win // 2]
            else:
                med_win[med_pos] = p5; med_pos = (med_pos + 1) % b2_win
                p_med = a512*p_med + (1.0-a512)*sorted(med_win)[b2_win // 2]
                pm2 = p_med
            L_m0 = 10.0*math.log10(max(pm2, 1e-12))
            L_m5 = L_m0 - 5.0
            if L_m5 >= L_det2: L_det2 = L_m5
            elif L_m0 < L_det2: L_det2 += c_b2*(L_m0 - L_det2)

            L_eff = max(L_det1, L_det2, L_det3)
            if L_ref[b] is not None and blk_energy[b] > 0:
                gr = 10.0**(m.eval_curve(L_ref[b])/20.0)
                gp = 10.0**(m.eval_curve(L_eff)/20.0)
                sig_e += blk_energy[b]*gr*gr; err_e += blk_energy[b]*(gp-gr)**2
                max_dL = max(max_dL, abs(L_ref[b] - L_eff))
        snr = 10.0*math.log10(sig_e / max(err_e, 1e-30))
        snrs[clip] = (snr, max_dL)
    return snrs

for name, kw in [
    ("old B2, .980 W14 rel=0   ", dict(use_pf_b2=False, b2_win=97, hist_dec=0.980, W_init=14.0, b3_tau_rel=0.0)),
    ("NEW B2, .980 W14 rel=0   ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.980, W_init=14.0, b3_tau_rel=0.0)),
    ("NEW B2, .960 W8  rel=2.0 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.960, W_init=8.0,  b3_tau_rel=2.0)),
    ("NEW B2, .965 W10 rel=1.5 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.965, W_init=10.0, b3_tau_rel=1.5)),
    ("NEW B2, .970 W10 rel=1.0 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.970, W_init=10.0, b3_tau_rel=1.0)),
    ("NEW B2, .970 W12 rel=0.8 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.970, W_init=12.0, b3_tau_rel=0.8)),
    ("NEW B2, .972 W12 rel=0.6 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.972, W_init=12.0, b3_tau_rel=0.6)),
    ("NEW B2, .975 W12 rel=0.5 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.975, W_init=12.0, b3_tau_rel=0.5)),
    ("NEW B2, .950 W8  rel=2.0 ", dict(use_pf_b2=True,  b2_win=95, hist_dec=0.950, W_init=8.0,  b3_tau_rel=2.0)),
    ("NEW B2, FIFO40 W12 rel=2 ", dict(use_pf_b2=True,  b2_win=95, fifo_len=40,    W_init=12.0, b3_tau_rel=2.0)),
    ("NEW B2, FIFO30 W10 rel=2 ", dict(use_pf_b2=True,  b2_win=95, fifo_len=30,    W_init=10.0, b3_tau_rel=2.0)),
    ("NEW B2, FIFO20 W8  rel=2 ", dict(use_pf_b2=True,  b2_win=95, fifo_len=20,    W_init=8.0,  b3_tau_rel=2.0)),
]:
    res = eval_new_b2_b3(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
    print(f"{name:26s} avg={avg:5.2f} dB || {s}")
