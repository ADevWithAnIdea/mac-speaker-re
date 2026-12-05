import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import oracle
import p31_test_full_model_5clips as m

SR = 48000

# === PART 1: Test Branch 2 release target offset (1.5 vs 0.691 vs 0.0) on all 5 real clips! ===
print("=== PART 1: BRANCH 2 RELEASE TARGET OFFSET ON ALL 5 REAL CLIPS ===")
def eval_b2_off(b2_rel_off=0.0, b2_atk_off=5.0, b2_tau=2.31, guard_rate="4096",
                W_init=14.0, hist_dec=0.980, rise_guard_512_tau=0.0):
    snrs = {}
    for clip in m.CLIPS:
        pf64, p512, L_ref, blk_energy = m.CACHE[clip]
        n_blk = len(p512)

        L_det1 = -18.0; tau1 = 64.0; a_ad = math.exp(-64.0 / (SR * 0.64)); dt64 = 64.0 / SR
        p_init_b2 = 10.0 ** ((-18.0 + b2_rel_off) / 10.0)
        med_win = [p_init_b2] * 97; med_pos = 0; a512 = math.exp(-512.0 / (SR * 0.030))
        p_med = p_init_b2; L_det2 = -18.0; c_b2 = 1.0 - math.exp(-512.0 / (SR * b2_tau))

        NB = 321; hist_w = [0.0]*NB; hist_p = [0.0]*NB
        def l2bin(L): return max(0, min(NB - 1, int(round((L + 70.0) * 4.0))))
        b3_off = 0.691
        p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
        bi0 = l2bin(-18.0); hist_w[bi0] = W_init; hist_p[bi0] = W_init * p_init_b3

        det3_win = [0.0]*8; det3_wpos = 0; det3_cnt = 0
        p_gate = p_init_b3; a_gate = math.exp(-4096.0 / (SR * 1.0))
        L_det3 = -120.0; L_d3_track = -18.0; L_I = -18.0
        p4k_pipe = [0.0]*3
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

            if b > 0 and (b % 8) == 0:
                p4_raw = acc4k / 8.0; acc4k = 0.0
                p4k_pipe.append(p4_raw); p4 = p4k_pipe.pop(0)
                det3_win[det3_wpos] = p4; det3_wpos = (det3_wpos + 1) % 8; det3_cnt += 1
                pm = sum(det3_win) / 8.0
                Lm = 10.0*math.log10(max(pm, 1e-18)) - b3_off
                p_gate = a_gate*p_gate + (1.0-a_gate)*p4_raw
                L_gate_ref = 10.0*math.log10(max(p_gate, 1e-18)) - b3_off

                if Lm > -70.0:
                    for j in range(NB):
                        if hist_w[j] > 0.0: hist_w[j] *= hist_dec; hist_p[j] *= hist_dec
                    bi = l2bin(Lm); hist_w[bi] += 1.0; hist_p[bi] += pm
                    b_min = l2bin(L_gate_ref - 18.0)
                    wg = sum(hist_w[b_min:]); pg = sum(hist_p[b_min:])
                    if wg > 1e-9:
                        L_I = 10.0*math.log10(max(pg/wg, 1e-18)) - b3_off
                        if guard_rate == "4096":
                            L_up_cap = 10.0*math.log10(max(p4_raw, 1e-18)) - 2.0
                            L_dn_flr = 10.0*math.log10(max(p4_raw, 1e-18))
                            if L_I > L_d3_track and L_up_cap > L_d3_track:
                                L_d3_track = min(L_I, L_up_cap)
                            elif L_I < L_d3_track and L_dn_flr < L_d3_track:
                                L_d3_track = max(L_I, L_dn_flr)
                            if det3_cnt >= 10: L_det3 = L_d3_track

            p5 = p512[b]; acc4k += p5

            if rise_guard_512_tau > 0:
                p_g512 = a_g512 * p_g512 + (1.0 - a_g512) * p5
                L_up_cap = 10.0*math.log10(max(p_g512, 1e-18)) - 2.0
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
            L_m_atk = 10.0*math.log10(max(p_med, 1e-12)) - b2_atk_off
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
    ("b2_rel=1.50 (old)       ", dict(b2_rel_off=1.50)),
    ("b2_rel=0.691            ", dict(b2_rel_off=0.691)),
    ("b2_rel=0.00 (NEW PROVED)", dict(b2_rel_off=0.00)),
    ("b2_rel=0.00 + g512 30ms ", dict(b2_rel_off=0.00, rise_guard_512_tau=0.030)),
    ("b2_rel=0.00 + g512 50ms ", dict(b2_rel_off=0.00, rise_guard_512_tau=0.050)),
    ("b2_rel=0.00 + g512 80ms ", dict(b2_rel_off=0.00, rise_guard_512_tau=0.080)),
]:
    res = eval_b2_off(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
    print(f"  {name:24s} avg={avg:5.2f} dB || {s}")

# === PART 2: PURE Branch 3 (-14 -> -18.0 with p28=-25) block-by-block for T_on=4, 15, 24s! ===
print("\n=== PART 2: PURE BRANCH 3 CURVE (-14 -> -18.0, p28=-25, no Branch 2 floor!) ===")
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if m.eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

for T_on in [4, 15, 24]:
    N = SR * (T_on + 20)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-18.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T_on else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    k0 = (T_on * SR) // 4096
    print(f"\n  --- PURE B3: T_on={T_on}s (-14 -> -18.0, L_inf=-18.00) ---")
    prev_f = None
    for dk in range(0, 220, 12):
        ki = k0 + dk
        s0 = ki * 4096 + 384; s1 = ki * 4096 + 512
        if s1 + 144 > N: break
        gs = [y[2*(i+144)] / x[2*i] for i in range(s0, s1) if abs(x[2*i]) > 1e-5]
        gs.sort()
        Lv = inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))
        # Convert to power fraction f = (10^(Lv/10) - 10^(-18/10)) / (10^(-14/10) - 10^(-18/10))
        p = 10.0**(Lv/10.0); p1 = 10.0**(-14.0/10.0); p2 = 10.0**(-18.0/10.0)
        f = (p - p2) / (p1 - p2)
        rat = (f / prev_f) if (prev_f and prev_f > 0.01 and f > 0.005) else 0.0
        print(f"    dk={dk:3d} ({dk*4096/SR:5.2f}s): L={Lv:8.4f}  frac_p1={f:+.5f}  rat12={rat:.4f} (per_blk={rat**(1/12) if rat>0 else 0:.5f})")
        prev_f = f
