import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import p31_test_full_model_5clips as m

SR = 48000

def trace_clip(clip, W_init=14.0, hist_dec=0.985, win_len=8, rel_gate=18.0, gate_tau=1.0,
               sil_blks=19, act_trig=4, b2_len=97, b3_off=0.691, clamp_off=2.0, fall_off=1.0, use_b3_delay=3):
    pf64, p512, L_ref, blk_energy = m.CACHE[clip]
    n_blk = len(p512)

    L_det1 = -18.0
    tau1 = 64.0
    a_ad = math.exp(-64.0 / (SR * 0.64))
    dt64 = 64.0 / SR

    p_init_b2 = 10.0 ** ((-18.0 + 1.5) / 10.0)
    med_win = [p_init_b2] * b2_len
    med_pos = 0
    a512 = math.exp(-512.0 / (SR * 0.030))
    p_med = p_init_b2
    L_det2 = -18.0
    c_b2 = 1.0 - math.exp(-512.0 / (SR * 2.31))

    NB = 321
    hist_w = [0.0] * NB
    hist_p = [0.0] * NB
    def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
    p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
    bi0 = l2bin(-18.0)
    hist_w[bi0] = W_init
    hist_p[bi0] = W_init * p_init_b3

    det3_win = [0.0] * win_len
    det3_wpos = 0
    p_gate = p_init_b3
    a_gate = math.exp(-4096.0 / (SR * gate_tau))
    p_st = p_init_b3
    a_st = math.exp(-4096.0 / (SR * 0.25))
    L_det3 = -18.0
    b3_frozen = False
    p4k_pipe = [0.0] * (use_b3_delay + 1)

    sil_cnt = 0; act_cnt = 0; was_sil = False
    acc4k = 0.0

    rows = []
    for b in range(n_blk):
        for s in range(8):
            idx64 = b * 8 + s
            if idx64 < len(pf64):
                L_f1 = 10.0 * math.log10(max(pf64[idx64], 1e-12)) - 1.0
                L_f8 = L_f1 - 7.0
                if L_f8 > -70.0:
                    tau1 = a_ad * tau1 + (1.0 - a_ad) * 0.064
                if L_f8 >= L_det1:
                    L_det1 = L_f8
                elif L_f1 < L_det1:
                    L_det1 += (1.0 - math.exp(-dt64 / tau1)) * (L_f1 - L_det1)

        if b > 0 and (b % 8) == 0:
            p4_raw = acc4k / 8.0
            acc4k = 0.0
            p4k_pipe.append(p4_raw)
            p4 = p4k_pipe.pop(0)
            det3_win[det3_wpos] = p4
            det3_wpos = (det3_wpos + 1) % win_len
            pm = sum(det3_win) / win_len
            Lm = 10.0 * math.log10(max(pm, 1e-18)) - b3_off
            p_gate = a_gate * p_gate + (1.0 - a_gate) * p4_raw
            L_gate_ref = 10.0 * math.log10(max(p_gate, 1e-18)) - b3_off
            p_st = a_st * p_st + (1.0 - a_st) * p4_raw
            L_st_cap = 10.0 * math.log10(max(p_st, 1e-18)) - clamp_off
            L_st_flr = 10.0 * math.log10(max(p_st, 1e-18)) - fall_off
            if Lm > -70.0:
                for j in range(NB):
                    if hist_w[j] > 0.0:
                        hist_w[j] *= hist_dec
                        hist_p[j] *= hist_dec
                bi = l2bin(Lm)
                hist_w[bi] += 1.0
                hist_p[bi] += pm
                b_min = l2bin(L_gate_ref - rel_gate)
                wg = sum(hist_w[b_min:])
                pg = sum(hist_p[b_min:])
                if wg > 1e-9:
                    L_I_cur = 10.0 * math.log10(max(pg / wg, 1e-18)) - b3_off
                    if L_I_cur > L_det3:
                        if L_I_cur < L_st_cap:
                            L_det3 = L_I_cur; b3_frozen = False
                        elif not b3_frozen:
                            L_det3 = min(L_I_cur, L_st_cap); b3_frozen = True
                    elif L_I_cur < L_det3:
                        if L_st_flr < L_det3:
                            L_det3 = max(L_I_cur, L_st_flr) if L_I_cur < L_st_flr else L_I_cur
                            b3_frozen = False

        p5 = p512[b]
        acc4k += p5
        L_blk = 10.0 * math.log10(max(p5, 1e-18)) - 1.5
        if L_blk < -65.0:
            sil_cnt += 1; act_cnt = 0
            if sil_cnt >= sil_blks: was_sil = True
        else:
            act_cnt += 1
            if was_sil and act_cnt == act_trig:
                if L_blk < L_det3 - 6.0:
                    drop = min(1.5, max(0.0, 0.5 * (L_det3 - L_blk)))
                    L_det3 -= drop
                    if L_det1 > L_det3: L_det1 = L_det3
                    if L_det2 > L_det3: L_det2 = L_det3
                    p_new = 10.0 ** ((L_det3 + b3_off) / 10.0)
                    hist_w = [0.0] * NB; hist_p = [0.0] * NB
                    bn = l2bin(L_det3); hist_w[bn] = W_init; hist_p[bn] = W_init * p_new
                    b3_frozen = False
                was_sil = False
            if act_cnt >= act_trig: sil_cnt = 0

        med_win[med_pos] = p5
        med_pos = (med_pos + 1) % b2_len
        p_m_in = sorted(med_win)[b2_len // 2]
        p_med = a512 * p_med + (1.0 - a512) * p_m_in
        L_m1 = 10.0 * math.log10(max(p_med, 1e-12)) - 1.5
        L_m5 = L_m1 - 3.5
        if L_m5 >= L_det2: L_det2 = L_m5
        elif L_m1 < L_det2: L_det2 += c_b2 * (L_m1 - L_det2)

        L_eff = max(L_det1, L_det2, L_det3)
        if L_ref[b] is not None:
            rows.append((b, b*512/SR, L_ref[b], L_eff, L_ref[b]-L_eff, L_det1, L_det2, L_det3))

    print(f"\n=== {clip} ===")
    step = max(1, len(rows) // 25)
    print(f"  {'blk':>4s} {'t':>5s} | {'L_ref':>7s} {'L_eff':>7s} {'dL':>7s} | {'D1':>7s} {'D2':>7s} {'D3':>7s}")
    for r in rows[::step]:
        b, t, Lr, Le, dL, d1, d2, d3 = r
        print(f"  {b:4d} {t:5.2f} | {Lr:7.3f} {Le:7.3f} {dL:+7.3f} | {d1:7.3f} {d2:7.3f} {d3:7.3f}")

for c in ("step_transients", "system_sounds", "speech", "music_synth"):
    trace_clip(c)
