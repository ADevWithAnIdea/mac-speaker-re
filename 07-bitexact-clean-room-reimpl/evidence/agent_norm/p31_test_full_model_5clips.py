import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# Pre-extract per-512-block Oracle L_ref AND exact weighted power streams (p_fast64, p512, p4096) for all 5 clips!
CLIPS = ["step_transients", "stepped_pink", "system_sounds", "speech", "music_synth"]

def precompute_clip(clip):
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32")
    nf = len(xin) // 2
    n_blk = nf // 512

    # Sidechain Stage 1 + 80 Hz HPF (exact with blk0->blk1 reset)
    b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
    a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    k80 = math.tan(math.pi * 80.0 / SR)
    nrm = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
    b2_0, b2_1, b2_2 = nrm, -2.0*nrm, nrm
    a2_1, a2_2 = 2.0*(k80*k80 - 1.0)*nrm, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*nrm

    z = [[0.0]*4, [0.0]*4]
    a_pf = math.exp(-1.0 / (SR * 0.030))
    b_pf = 1.0 - a_pf
    pf = 0.0
    pf64 = []
    p512 = []
    acc512 = 0.0
    for i in range(nf):
        if i == 512:
            z = [[0.0]*4, [0.0]*4]
        p = 0.0
        for ch in range(2):
            xi = xin[2*i + ch]
            t = b1_0*xi + z[ch][0]; z[ch][0] = b1_1*xi - a1_1*t + z[ch][1]; z[ch][1] = b1_2*xi - a1_2*t
            w = b2_0*t + z[ch][2]; z[ch][2] = b2_1*t - a2_1*w + z[ch][3]; z[ch][3] = b2_2*t - a2_2*w
            p += w * w
        pf = a_pf * pf + b_pf * p
        if (i & 63) == 0:
            pf64.append(pf)
        acc512 += p
        if (i + 1) % 512 == 0:
            p512.append(acc512 / 512.0)
            acc512 = 0.0

    # Extract Oracle L_ref per 512-sample block AND energy weight per block (so we can compute EXACT audio SNR!)
    L_ref = []
    blk_energy = []
    for b in range(n_blk):
        i0 = b * 512
        e = sum(xin[2*(i-144)]**2 + xin[2*(i-144)+1]**2 for i in range(max(144, i0), min(nf, i0+512)))
        blk_energy.append(e)
        best_i, best_x = -1, 0.0
        for i in range(max(144, i0 + 256), min(nf, i0 + 512)):
            ax = abs(xin[2 * (i - 144)])
            if ax > best_x: best_x, best_i = ax, i
        if best_x > 1e-4:
            gr = ref[2 * best_i] / xin[2 * (best_i - 144)]
            L_ref.append(inv_curve(20.0 * math.log10(gr)) if gr > 0.05 else None)
        else:
            L_ref.append(None)
    return pf64, p512, L_ref, blk_energy

print("Precomputing 5 real clips...")
CACHE = {c: precompute_clip(c) for c in CLIPS}
print("Done precomputing!")

def eval_model(W_init=14.0, hist_dec=0.974, win_len=8, rel_gate=18.0, gate_tau=1.0,
               sil_blks=19, act_trig=4, b2_init_p=True, b3_clamp=True, b2_len=97,
               b3_off=0.691, clamp_off=2.0, fall_off=1.0, use_b3_delay=0):
    snrs = {}
    for clip in CLIPS:
        pf64, p512, L_ref, blk_energy = CACHE[clip]
        n_blk = len(p512)

        # Branch 1 state
        L_det1 = -18.0
        tau1 = 64.0
        a_ad = math.exp(-64.0 / (SR * 0.64))
        dt64 = 64.0 / SR

        # Branch 2 state
        p_init_b2 = 10.0 ** ((-18.0 + 1.5) / 10.0) if b2_init_p else 0.0
        med_win = [p_init_b2] * b2_len
        med_pos = 0
        a512 = math.exp(-512.0 / (SR * 0.030))
        p_med = p_init_b2
        L_det2 = -18.0
        c_b2 = 1.0 - math.exp(-512.0 / (SR * 2.31))

        # Branch 3 state: leaky histogram (0.25 dB bins from -70 to +10 dB => 321 bins)
        NB = 321
        hist_w = [0.0] * NB
        hist_p = [0.0] * NB
        def l2bin(L):
            idx = int(round((L + 70.0) * 4.0))
            return max(0, min(NB - 1, idx))
        p_init_b3 = 10.0 ** ((-18.0 + b3_off) / 10.0)
        bi0 = l2bin(-18.0)
        hist_w[bi0] = W_init
        hist_p[bi0] = W_init * p_init_b3

        det3_win = [0.0] * win_len
        det3_wpos = 0
        det3_cnt = 0
        p_gate = p_init_b3
        a_gate = math.exp(-4096.0 / (SR * gate_tau))
        p_st = p_init_b3
        a_st = math.exp(-4096.0 / (SR * 0.25))
        L_det3 = -18.0
        b3_frozen = False
        L_I_cur = -18.0
        p4k_pipe = [0.0] * (use_b3_delay + 1)

        # Silence-to-quiet catch-up
        sil_cnt = 0
        act_cnt = 0
        was_sil = False

        acc4k = 0.0
        acc4k_cnt = 0

        sig_e = 0.0
        err_e = 0.0
        max_dL = 0.0

        for b in range(n_blk):
            # 1) Run 8 steps of Branch 1 (samples b*512 + 0, 64, ..., 448)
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

            # 2) Branch 3 fires on b % 8 == 0 (using previous 4096 samples)
            if b > 0 and (b % 8) == 0:
                p4_raw = acc4k / 8.0
                acc4k = 0.0
                p4k_pipe.append(p4_raw)
                p4 = p4k_pipe.pop(0)

                det3_win[det3_wpos] = p4
                det3_wpos = (det3_wpos + 1) % win_len
                det3_cnt += 1
                pm = sum(det3_win) / win_len
                Lm = 10.0 * math.log10(max(pm, 1e-18)) - b3_off

                p_gate = a_gate * p_gate + (1.0 - a_gate) * p4_raw
                L_gate_ref = 10.0 * math.log10(max(p_gate, 1e-18)) - b3_off
                p_st = a_st * p_st + (1.0 - a_st) * p4_raw
                L_st_cap = 10.0 * math.log10(max(p_st, 1e-18)) - clamp_off
                L_st_flr = 10.0 * math.log10(max(p_st, 1e-18)) - fall_off

                if Lm > -70.0:
                    # Decay histogram bins on active blocks
                    if hist_dec < 1.0:
                        for j in range(NB):
                            if hist_w[j] > 0.0:
                                hist_w[j] *= hist_dec
                                hist_p[j] *= hist_dec
                    bi = l2bin(Lm)
                    hist_w[bi] += 1.0
                    hist_p[bi] += pm

                    # Relative gate threshold
                    thresh = L_gate_ref - rel_gate
                    b_min = l2bin(thresh)
                    wg = sum(hist_w[b_min:])
                    pg = sum(hist_p[b_min:])
                    if wg > 1e-9:
                        L_I_cur = 10.0 * math.log10(max(pg / wg, 1e-18)) - b3_off
                        if b3_clamp:
                            if L_I_cur > L_det3:
                                if L_I_cur < L_st_cap:
                                    L_det3 = L_I_cur
                                    b3_frozen = False
                                elif not b3_frozen:
                                    L_det3 = min(L_I_cur, L_st_cap)
                                    b3_frozen = True
                            elif L_I_cur < L_det3:
                                if L_st_flr < L_det3:
                                    L_det3 = max(L_I_cur, L_st_flr) if L_I_cur < L_st_flr else L_I_cur
                                    b3_frozen = False
                        else:
                            L_det3 = L_I_cur

            # 3) Branch 2 (512-sample hop) + silence-to-quiet catch-up
            p5 = p512[b]
            acc4k += p5
            L_blk = 10.0 * math.log10(max(p5, 1e-18)) - 1.5
            if L_blk < -65.0:
                sil_cnt += 1
                act_cnt = 0
                if sil_cnt >= sil_blks:
                    was_sil = True
            else:
                act_cnt += 1
                if was_sil and act_cnt == act_trig:
                    if L_blk < L_det3 - 6.0:
                        drop = min(1.5, max(0.0, 0.5 * (L_det3 - L_blk)))
                        L_det3 -= drop
                        if L_det1 > L_det3: L_det1 = L_det3
                        if L_det2 > L_det3: L_det2 = L_det3
                        # Shift histogram down too
                        p_new = 10.0 ** ((L_det3 + b3_off) / 10.0)
                        hist_w = [0.0] * NB
                        hist_p = [0.0] * NB
                        bn = l2bin(L_det3)
                        hist_w[bn] = W_init
                        hist_p[bn] = W_init * p_new
                        b3_frozen = False
                    was_sil = False
                if act_cnt >= act_trig:
                    sil_cnt = 0

            med_win[med_pos] = p5
            med_pos = (med_pos + 1) % b2_len
            p_m_in = sorted(med_win)[b2_len // 2]
            p_med = a512 * p_med + (1.0 - a512) * p_m_in
            L_m1 = 10.0 * math.log10(max(p_med, 1e-12)) - 1.5
            L_m5 = L_m1 - 3.5
            if L_m5 >= L_det2:
                L_det2 = L_m5
            elif L_m1 < L_det2:
                L_det2 += c_b2 * (L_m1 - L_det2)

            L_eff = max(L_det1, L_det2, L_det3)
            if L_ref[b] is not None and blk_energy[b] > 0:
                gr = 10.0 ** (eval_curve(L_ref[b]) / 20.0)
                gp = 10.0 ** (eval_curve(L_eff) / 20.0)
                sig_e += blk_energy[b] * gr * gr
                err_e += blk_energy[b] * (gp - gr) ** 2
                max_dL = max(max_dL, abs(L_ref[b] - L_eff))
        snr = 10.0 * math.log10(sig_e / max(err_e, 1e-30))
        snrs[clip] = (snr, max_dL)
    return snrs

for name, kw in [
    ("hist_dec=0.974 W=14 rel=18", dict(W_init=14.0, hist_dec=0.974, rel_gate=18.0)),
    ("hist_dec=0.970 W=14 rel=18", dict(W_init=14.0, hist_dec=0.970, rel_gate=18.0)),
    ("hist_dec=0.985 W=14 rel=18", dict(W_init=14.0, hist_dec=0.985, rel_gate=18.0)),
    ("hist_dec=0.974 W=14 rel=20", dict(W_init=14.0, hist_dec=0.974, rel_gate=20.0)),
    ("hist_dec=0.974 W=12 rel=20", dict(W_init=12.0, hist_dec=0.974, rel_gate=20.0)),
    ("hist_dec=0.974 W=14 dly=3 ", dict(W_init=14.0, hist_dec=0.974, rel_gate=18.0, use_b3_delay=3)),
]:
    res = eval_model(**kw)
    avg = sum(v[0] for v in res.values()) / len(res)
    s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in CLIPS)
    print(f"{name:27s} avg={avg:5.2f} dB || {s}")
