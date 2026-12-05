import math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def run_v6(no_dnflr=True, rise_guard_512_tau=0.050, rise_guard_db=2.0,
           b2_rel_off=0.0, W_init=14.0, hist_dec=0.980, rel_gate=18.0,
           win_len=8, b3_delay=2, trace=None):
    snrs = {}
    for clip in m.CLIPS:
        pf64, p512, L_ref, blk_energy = m.CACHE[clip]
        n_blk = len(p512)

        L_det1 = -18.0; tau1 = 64.0; a_ad = math.exp(-64.0 / (SR * 0.64)); dt64 = 64.0 / SR
        p_init_b2 = 10.0 ** ((-18.0 + b2_rel_off) / 10.0)
        med_win = [p_init_b2] * 97; med_pos = 0; a512 = math.exp(-512.0 / (SR * 0.030))
        p_med = p_init_b2; L_det2 = -18.0; c_b2 = 1.0 - math.exp(-512.0 / (SR * 2.31))

        NB = 321; hist_w = [0.0]*NB; hist_p = [0.0]*NB
        def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
        b3_off = 0.691
        p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
        bi0 = l2bin(-18.0); hist_w[bi0] = W_init; hist_p[bi0] = W_init * p_init_b3

        det3_win = [0.0]*win_len; det3_wpos = 0; det3_cnt = 0
        p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * 1.0))
        L_det3 = -120.0; L_d3_track = -18.0; L_I = -18.0
        p4k_pipe = [0.0]*(b3_delay + 1)
        p_g512 = p_init_b3
        a_g512 = math.exp(-512.0 / (SR * rise_guard_512_tau)) if rise_guard_512_tau > 0 else 0.0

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

            ev = ""
            Lm_pr = -120.0; gRef_pr = -120.0
            if b > 0 and (b % 8) == 0:
                p4_raw = acc4k / 8.0; acc4k = 0.0
                p4k_pipe.append(p4_raw); p4 = p4k_pipe.pop(0)
                det3_win[det3_wpos] = p4; det3_wpos = (det3_wpos + 1) % win_len; det3_cnt += 1
                pm = sum(det3_win) / win_len
                Lm = 10.0*math.log10(max(pm, 1e-18)) - b3_off
                Lm_pr = Lm
                p_gate = a_gate*p_gate + (1.0-a_gate)*p4_raw
                L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off
                gRef_pr = L_gate_ref

                if Lm > -70.0:
                    for j in range(NB):
                        if hist_w[j] > 0.0: hist_w[j] *= hist_dec; hist_p[j] *= hist_dec
                    bi = l2bin(Lm); hist_w[bi] += 1.0; hist_p[bi] += pm
                    b_min = l2bin(L_gate_ref - rel_gate)
                    wg = sum(hist_w[b_min:]); pg = sum(hist_p[b_min:])
                    if wg > 1e-9:
                        L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                        L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - rise_guard_db
                        L_dn_flr = 10.0*math.log10(max(p4_raw, 1e-18))
                        if L_I > L_d3_track and L_up_cap > L_d3_track:
                            L_d3_track = min(L_I, L_up_cap); ev += "UP4k "
                        elif L_I < L_d3_track:
                            if no_dnflr:
                                L_d3_track = L_I; ev += "DN4k "
                            elif L_dn_flr < L_d3_track:
                                L_d3_track = max(L_I, L_dn_flr); ev += "DN4k "
                        if det3_cnt >= 10: L_det3 = L_d3_track

            p5 = p512[b]; acc4k += p5

            if rise_guard_512_tau > 0:
                p_g512 = a_g512 * p_g512 + (1.0 - a_g512) * p5
                L_up_cap = 10.0*math.log10(max(p_g512, 1e-18)) - rise_guard_db
                if L_I > L_d3_track and L_up_cap > L_d3_track:
                    L_d3_track = min(L_I, L_up_cap); ev += "UP512 "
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
                            ev += "DROP1.5 "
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
            L_m_rel = 10.0*math.log10(max(p_med, 1e-12)) - b2_rel_off
            L_m_atk = 10.0*math.log10(max(p_med, 1e-12)) - 5.0
            if L_m_atk >= L_det2: L_det2 = L_m_atk
            elif L_m_rel < L_det2: L_det2 += c_b2*(L_m_rel - L_det2)

            L_eff = max(L_det1, L_det2, L_det3)
            if L_ref[b] is not None and blk_energy[b] > 0:
                gr = 10.0**(m.eval_curve(L_ref[b])/20.0)
                gp = 10.0**(m.eval_curve(L_eff)/20.0)
                sig_e += blk_energy[b]*gr*gr; err_e += blk_energy[b]*(gp-gr)**2
                max_dL = max(max_dL, abs(L_ref[b] - L_eff))
            if trace and trace[0] == clip and trace[1] <= b <= trace[2] and (b % 4 == 0 or ev):
                Lr_s = f"{L_ref[b]:7.3f}" if L_ref[b] is not None else "   None"
                print(f"  b={b:4d}({b%8}) blk={L_blk:6.1f} ref={Lr_s} eff={L_eff:7.3f} | D1={L_det1:6.2f} D2={L_det2:6.2f} D3={L_det3:6.2f} LI={L_I:6.2f} Lm={Lm_pr:6.1f} gR={gRef_pr:6.1f} {ev}")
        snr = 10.0*math.log10(sig_e / max(err_e, 1e-30))
        snrs[clip] = (snr, max_dL)
    return snrs

for name, kw in [
    ("with_dnflr, g512=0      ", dict(no_dnflr=False, rise_guard_512_tau=0.0)),
    ("NO_dnflr,   g512=0      ", dict(no_dnflr=True,  rise_guard_512_tau=0.0)),
    ("NO_dnflr,   g512=50ms   ", dict(no_dnflr=True,  rise_guard_512_tau=0.050)),
    ("NO_dnflr,   g512=80ms   ", dict(no_dnflr=True,  rise_guard_512_tau=0.080)),
    ("NO_dnflr,   g512=120ms  ", dict(no_dnflr=True,  rise_guard_512_tau=0.120)),
    ("NO_dnflr,   g512=150ms  ", dict(no_dnflr=True,  rise_guard_512_tau=0.150)),
]:
    res = run_v6(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
    print(f"{name:25s} avg={avg:5.2f} dB || {s}")

print("\n=== TRACE system_sounds b=60..190 ===")
run_v6(no_dnflr=True, rise_guard_512_tau=0.080, trace=("system_sounds", 60, 190))
