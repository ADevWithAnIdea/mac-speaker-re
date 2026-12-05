import math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def eval_clean(W_init=14.0, hist_dec=0.980, win_len=8, b3_delay=2, rel_gate=18.0, gate_tau=1.0,
               guard_rate="4096", rise_guard=2.0, fall_guard=0.0,
               gap_rel=25.0, sil_blks=17, act_trig=3, onset_hi_rel=10.0, onset_lo_rel=32.0,
               onset_jump_db=8.0, d3_start_cnt=10):
    snrs = {}
    for clip in m.CLIPS:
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
        bi0 = l2bin(-18.0); hist_w[bi0] = W_init; hist_p[bi0] = W_init * p_init_b3

        det3_win = [0.0]*win_len; det3_wpos = 0; det3_cnt = 0
        p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * gate_tau))
        L_det3 = -120.0; L_d3_track = -18.0; L_I = -18.0
        p4k_pipe = [0.0]*(b3_delay + 1)

        sil_cnt = 0; act_cnt = 0; was_sil = False; min_gap_L = 0.0
        acc4k = 0.0

        sig_e = 0.0; err_e = 0.0; max_dL = 0.0

        for b in range(n_blk):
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
                p_gate = a_gate*p_gate + (1.0-a_gate)*p4_raw
                L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off

                if Lm > -70.0:
                    for j in range(NB):
                        if hist_w[j] > 0.0: hist_w[j] *= hist_dec; hist_p[j] *= hist_dec
                    bi = l2bin(Lm); hist_w[bi] += 1.0; hist_p[bi] += pm
                    b_min = l2bin(L_gate_ref - rel_gate)
                    wg = sum(hist_w[b_min:]); pg = sum(hist_p[b_min:])
                    if wg > 1e-9:
                        L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                        if guard_rate == "4096":
                            L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - rise_guard
                            L_dn_flr = 10.0*math.log10(max(p4_raw, 1e-18)) - fall_guard
                            if L_I > L_d3_track and L_up_cap > L_d3_track:
                                L_d3_track = min(L_I, L_up_cap)
                            elif L_I < L_d3_track and L_dn_flr < L_d3_track:
                                L_d3_track = max(L_I, L_dn_flr)
                            if det3_cnt >= d3_start_cnt: L_det3 = L_d3_track

            p5 = p512[b]; acc4k += p5

            if guard_rate == "512":
                L_up_cap = 10.0*math.log10(max(p5, 1e-18)) - rise_guard
                L_dn_flr = 10.0*math.log10(max(p5, 1e-18)) - fall_guard
                if L_I > L_d3_track and L_up_cap > L_d3_track:
                    L_d3_track = min(L_I, L_up_cap)
                elif L_I < L_d3_track and L_dn_flr < L_d3_track:
                    L_d3_track = max(L_I, L_dn_flr)
                if det3_cnt >= d3_start_cnt: L_det3 = L_d3_track

            L_cur_ref = max(L_det1, L_det2, L_det3)
            L_blk = 10.0*math.log10(max(p5, 1e-18)) - b3_off
            in_gap = (L_blk < L_cur_ref - gap_rel)
            if in_gap and not (was_sil and L_blk > min_gap_L + onset_jump_db and L_blk > L_cur_ref - onset_lo_rel):
                sil_cnt += 1; act_cnt = 0
                if sil_cnt == 1 or L_blk < min_gap_L: min_gap_L = L_blk
                if sil_cnt >= sil_blks: was_sil = True
            else:
                if was_sil and L_blk > L_cur_ref - onset_lo_rel and L_blk > -70.0:
                    act_cnt += 1
                    if act_cnt == act_trig:
                        if L_blk < L_cur_ref - onset_hi_rel:
                            L_d3_track -= 1.5; L_I -= 1.5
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
            if L_ref[b] is not None and blk_energy[b] > 0:
                gr = 10.0**(m.eval_curve(L_ref[b])/20.0)
                gp = 10.0**(m.eval_curve(L_eff)/20.0)
                sig_e += blk_energy[b]*gr*gr; err_e += blk_energy[b]*(gp-gr)**2
                max_dL = max(max_dL, abs(L_ref[b] - L_eff))
        snr = 10.0*math.log10(sig_e / max(err_e, 1e-30))
        snrs[clip] = (snr, max_dL)
    return snrs

for name, kw in [
    ("lo=38 j=3  g4k W14 .980 ", dict(onset_lo_rel=38.0, onset_jump_db=3.0, guard_rate="4096")),
    ("lo=32 j=8  g4k W14 .980 ", dict(onset_lo_rel=32.0, onset_jump_db=8.0, guard_rate="4096")),
    ("lo=30 j=10 g4k W14 .980 ", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="4096")),
    ("lo=28 j=10 g4k W14 .980 ", dict(onset_lo_rel=28.0, onset_jump_db=10.0, guard_rate="4096")),
    ("lo=32 j=8  g512 W14 .980", dict(onset_lo_rel=32.0, onset_jump_db=8.0, guard_rate="512")),
    ("lo=30 j=10 g512 W14 .980", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="512")),
    ("lo=30 j=10 g4k W13 .978 ", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="4096", W_init=13.0, hist_dec=0.978)),
    ("lo=30 j=10 g512 W13 .978", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="512",  W_init=13.0, hist_dec=0.978)),
    ("lo=30 j=10 g4k W14 .978 ", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="4096", W_init=14.0, hist_dec=0.978)),
    ("lo=30 j=10 g512 W14 .978", dict(onset_lo_rel=30.0, onset_jump_db=10.0, guard_rate="512",  W_init=14.0, hist_dec=0.978)),
]:
    res = eval_clean(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
    print(f"{name:26s} avg={avg:5.2f} dB || {s}")
