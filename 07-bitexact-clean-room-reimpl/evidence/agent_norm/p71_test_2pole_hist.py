import math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def run_2pole(r1=0.960, r2=0.960, W1_init=14.0, W2_init=14.0, rel_gate=22.0,
              win_len=8, b3_delay=2, guard_n=8, n_stages=2):
    snrs = {}
    for clip in m.CLIPS:
        pf64, p512, L_ref, blk_energy = m.CACHE[clip]
        n_blk = len(p512)

        L_det1 = -18.0; tau1 = 64.0; a_ad = math.exp(-64.0 / (SR * 0.64)); dt64 = 64.0 / SR
        p_init_b2 = 10.0 ** (-18.0 / 10.0)
        med_win = [p_init_b2] * 97; med_pos = 0; a512 = math.exp(-512.0 / (SR * 0.030))
        p_med = p_init_b2; L_det2 = -18.0; c_b2 = 1.0 - math.exp(-512.0 / (SR * 2.31))

        NB = 321
        h1_w = [0.0]*NB; h1_p = [0.0]*NB
        h2_w = [0.0]*NB; h2_p = [0.0]*NB
        h3_w = [0.0]*NB; h3_p = [0.0]*NB
        def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
        b3_off = 0.691
        p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
        bi0 = l2bin(-18.0)
        h1_w[bi0] = W1_init; h1_p[bi0] = W1_init * p_init_b3
        h2_w[bi0] = W2_init; h2_p[bi0] = W2_init * p_init_b3
        h3_w[bi0] = W2_init; h3_p[bi0] = W2_init * p_init_b3

        det3_win = [0.0]*win_len; det3_wpos = 0; det3_cnt = 0
        p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * 1.0))
        L_det3 = -120.0; L_d3_track = -18.0; L_I = -18.0
        p4k_pipe = [0.0]*(b3_delay + 1)
        slide_buf = [0.0] * guard_n; slide_pos = 0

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
                p_gate = a_gate*p_gate + (1.0-a_gate)*p4
                L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off

                if Lm > -70.0:
                    bi = l2bin(Lm)
                    for j in range(NB):
                        if h1_w[j] > 0.0 or h2_w[j] > 0.0 or h3_w[j] > 0.0:
                            h1_w[j] *= r1; h1_p[j] *= r1
                            if j == bi:
                                h1_w[j] += 1.0; h1_p[j] += pm
                            h2_w[j] = r2 * h2_w[j] + (1.0 - r2) * h1_w[j]
                            h2_p[j] = r2 * h2_p[j] + (1.0 - r2) * h1_p[j]
                            if n_stages == 3:
                                h3_w[j] = r2 * h3_w[j] + (1.0 - r2) * h2_w[j]
                                h3_p[j] = r2 * h3_p[j] + (1.0 - r2) * h2_p[j]
                    if h1_w[bi] == 0.0:
                        h1_w[bi] = 1.0; h1_p[bi] = pm
                        h2_w[bi] = (1.0 - r2); h2_p[bi] = (1.0 - r2) * pm
                        if n_stages == 3:
                            h3_w[bi] = (1.0 - r2)**2; h3_p[bi] = ((1.0 - r2)**2) * pm

                    hw = h3_w if n_stages == 3 else h2_w
                    hp = h3_p if n_stages == 3 else h2_p
                    b_min = l2bin(L_gate_ref - rel_gate)
                    wg = sum(hw[b_min:]); pg = sum(hp[b_min:])
                    if wg > 1e-9:
                        L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                        L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - 2.0
                        if L_I > L_d3_track and L_up_cap > L_d3_track:
                            L_d3_track = min(L_I, L_up_cap)
                        elif L_I < L_d3_track:
                            L_d3_track = L_I
                        if det3_cnt >= 10: L_det3 = L_d3_track

            p5 = p512[b]; acc4k += p5

            slide_buf[slide_pos] = p5; slide_pos = (slide_pos + 1) % guard_n
            p_g = sum(slide_buf) / guard_n
            L_up_cap = 10.0*math.log10(max(p_g, 1e-18)) - 2.0
            if L_I > L_d3_track and L_up_cap > L_d3_track:
                L_d3_track = min(L_I, L_up_cap)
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
                            for arr_w, arr_p in [(h1_w, h1_p), (h2_w, h2_p), (h3_w, h3_p)]:
                                nw = [0.0]*NB; np_ = [0.0]*NB
                                for j in range(NB):
                                    if arr_w[j] > 0.0:
                                        nj = max(0, j - shift_bins)
                                        nw[nj] += arr_w[j]; np_[nj] += arr_p[j]*scale_p
                                arr_w[:] = nw; arr_p[:] = np_
                        was_sil = False; sil_cnt = 0; act_cnt = 0
                elif not in_gap:
                    was_sil = False; sil_cnt = 0; act_cnt = 0

            med_win[med_pos] = p5; med_pos = (med_pos + 1) % 97
            p_m_in = sorted(med_win)[48]
            p_med = a512*p_med + (1.0-a512)*p_m_in
            L_m_rel = 10.0*math.log10(max(p_med, 1e-12))
            L_m_atk = L_m_rel - 5.0
            if L_m_atk >= L_det2: L_det2 = L_m_atk
            elif L_m_rel < L_det2: L_det2 += c_b2*(L_m_rel - L_det2)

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
    ("2-pole .960/.960 W=14/14 ", dict(r1=0.960, r2=0.960, W1_init=14.0, W2_init=14.0)),
    ("2-pole .960/.960 W=10/10 ", dict(r1=0.960, r2=0.960, W1_init=10.0, W2_init=10.0)),
    ("2-pole .960/.960 W=8/8   ", dict(r1=0.960, r2=0.960, W1_init=8.0,  W2_init=8.0)),
    ("2-pole .960/.960 W=6/6   ", dict(r1=0.960, r2=0.960, W1_init=6.0,  W2_init=6.0)),
    ("2-pole .960/.960 W=5/5   ", dict(r1=0.960, r2=0.960, W1_init=5.0,  W2_init=5.0)),
    ("2-pole .960/.960 W=4/4   ", dict(r1=0.960, r2=0.960, W1_init=4.0,  W2_init=4.0)),
    ("2-pole .955/.955 W=6/6   ", dict(r1=0.955, r2=0.955, W1_init=6.0,  W2_init=6.0)),
    ("2-pole .965/.965 W=8/8   ", dict(r1=0.965, r2=0.965, W1_init=8.0,  W2_init=8.0)),
    ("2-pole .960/.920 W=8/8   ", dict(r1=0.960, r2=0.920, W1_init=8.0,  W2_init=8.0)),
    ("2-pole .960/.940 W=8/8   ", dict(r1=0.960, r2=0.940, W1_init=8.0,  W2_init=8.0)),
    ("2-pole .950/.950 W=5/5   ", dict(r1=0.950, r2=0.950, W1_init=5.0,  W2_init=5.0)),
    ("3-pole .940/.940 W=4/4   ", dict(r1=0.940, r2=0.940, W1_init=4.0,  W2_init=4.0, n_stages=3)),
]:
    res = run_2pole(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
    print(f"{name:26s} avg={avg:5.2f} dB || {s}")
