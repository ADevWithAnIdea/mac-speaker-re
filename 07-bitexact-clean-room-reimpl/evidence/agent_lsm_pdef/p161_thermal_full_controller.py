"""Probe 161: Refine full-trace thermal controller (pre-block P, exact soft/hard/2nd-cut/cooldown) on Tw & Wf!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0; BS = 256; DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}
ov_t = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
ov_off = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def build_admittance_iir(rdc, bl, mms_g, rms, kms, en_lr2, rle2, le, le2, fs):
    mms = mms_g * 1e-3
    def pmul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q): r[i + j] += a * b
        return r
    def padd(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0.0) + (q[i] if i < len(q) else 0.0) for i in range(n)]
    Dm = [kms, rms, mms]; Nm = [0.0, bl * bl]
    if en_lr2 and le2 > 0.0 and rle2 > 0.0:
        De = [rle2, le2]
        Ne = [rdc * rle2, rdc * le2 + rle2 * (le + le2), le * le2]
    else:
        De = [1.0]; Ne = [rdc]
    num_s = pmul(De, Dm)
    den_s = padd(pmul(Ne, Dm), pmul(Nm, De))
    deg = max(len(num_s), len(den_s)) - 1
    while len(num_s) <= deg: num_s.append(0.0)
    while len(den_s) <= deg: den_s.append(0.0)
    c = 2.0 * fs
    def poly_pow(base, e):
        r = [1.0]
        for _ in range(e): r = pmul(r, base)
        return r
    bz = [0.0] * (deg + 1); az = [0.0] * (deg + 1)
    for k in range(deg + 1):
        term = pmul(poly_pow([1.0, -1.0], k), poly_pow([1.0, 1.0], deg - k))
        ck = c ** k
        for i, v in enumerate(term):
            bz[i] += num_s[k] * ck * v; az[i] += den_s[k] * ck * v
    a0 = az[0]
    bz = [v / a0 for v in bz]; az = [v / a0 for v in az]
    while len(bz) < 5: bz.append(0.0)
    while len(az) < 5: az.append(0.0)
    return bz, az

# Fetch Oracle waveforms ONCE for Tw 4k@0.25 (3s+3s) and Wf 1k@0.85 (6s+2s) and Wf 521@0.85 (4.5s)
def get_case(ch, freq, amp_h, heat_s, cool_s, amp_c):
    n1 = int(heat_s * SR); N = int((heat_s + cool_s) * SR)
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(N): x4[4*i+ch] = (amp_h if i < n1 else amp_c) * math.sin(w * i)
    y_ref = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t)[ch::4]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off)[ch::4]
    return x4[ch::4], y_ref, y0, N

xc_tw, yr_tw, y0_tw, N_tw = get_case(2, 4000.0, 0.25, 3.0, 3.0, 0.01)
xc_wf, yr_wf, y0_wf, N_wf = get_case(0, 1000.0, 0.85, 6.0, 2.0, 0.05)

# Compare sample-level gain of Oracle vs our sim block-by-block around b_soft, b_h1, b_h2!
def extract_bg(y, y0, N):
    nblk = N // BS; g = [1.0]*nblk
    for b in range(nblk):
        num = den = 0.0; base = b*BS
        for k in range(180, 256): u = y0[base+k]; num += y[base+k]*u; den += u*u
        if den > 1e-10: g[b] = num/den
    return g

gr_tw = extract_bg(yr_tw, y0_tw, N_tw)
gr_wf = extract_bg(yr_wf, y0_wf, N_wf)

# WAIT A SECOND! Look at Wf 1k@0.85: check if Oracle's thermal filter uses T_vc from
# PRE-gain or POST-gain during the current block, AND check why Wf 1k hit b=214 at 139.57C!
# Let's check exact T_vc when integrating sample-by-sample OR using p_unit * g_prev^2!
for name, ch, xc, yr, y0, gr, N in [
    ("Tw 4k@0.25", 2, xc_tw, yr_tw, y0_tw, gr_tw, N_tw),
    ("Wf 1k@0.85", 0, xc_wf, yr_wf, y0_wf, gr_wf, N_wf),
]:
    is_tw = (ch >= 2); hi_sp = 7 if is_tw else 6; hi_th = 19 if is_tw else 18
    rdc = pv[(hi_sp<<10)|1]; bl = pv[(hi_sp<<10)|4]; mms_g = pv[(hi_sp<<10)|5]
    rms = pv[(hi_sp<<10)|6]; kms = pv[(hi_sp<<10)|7]
    en_lr2 = pv[(hi_sp<<10)|13] > 0.5; rle2 = pv[(hi_sp<<10)|15]; le = pv[(hi_sp<<10)|16]; le2 = pv[(hi_sp<<10)|17]
    bz, az = build_admittance_iir(rdc, bl, mms_g, rms, kms, en_lr2, rle2, le, le2, SR)
    vgain = pv[(1034+ch)*1024]
    rth_vc = pv[(hi_th<<10)|3]; tau_vc = pv[(hi_th<<10)|4]
    rth_mg = pv[(hi_th<<10)|5]; tau_mg = pv[(hi_th<<10)|6]
    t_amb = pv[(hi_th<<10)|7]
    t_soft = pv[(1034+ch)*1024+4]; t_hard = pv[(1034+ch)*1024+3]; t_head = pv[(1034+ch)*1024+26]
    t_lim = t_hard + t_head
    g_floor = 10.0 ** (-pv[(1034+ch)*1024+25] / 20.0)
    a_vc = math.exp(-DT / tau_vc); a_mg = math.exp(-DT / tau_mg)
    alpha_slow = 1.0 - math.exp(-math.log(100.0) * DT / (pv[1048578] * 1e-3))

    # Measure P_unit per block
    z = [0.0]*4
    nblk = N // BS
    p_u_arr = [0.0]*nblk
    for b in range(nblk):
        sp = 0.0; base = b*BS
        for k in range(BS):
            v = xc[base+k]*vgain
            curr = bz[0]*v + z[0]
            z[0] = bz[1]*v - az[1]*curr + z[1]
            z[1] = bz[2]*v - az[2]*curr + z[2]
            z[2] = bz[3]*v - az[3]*curr + z[3]
            z[3] = bz[4]*v - az[4]*curr
            sp += v*curr
        p_u_arr[b] = max(sp/BS, 0.0)

    # Check exact T_vc using ACTUAL gr[b-1] (pre-block gain) vs gr[b] (post-block gain) AND check Wf with/without LR2!
    dTv = dTm = 0.0
    for b in range(nblk):
        gp = gr[b-1] if b > 0 else 1.0
        p_act = p_u_arr[b] * gp * gp
        dTv = a_vc*dTv + (1.0-a_vc)*rth_vc*p_act
        dTm = a_mg*dTm + (1.0-a_mg)*rth_mg*p_act
        if b in (128, 185, 396) and is_tw:
            print(f"  {name} (pre-g) b={b}: T={t_amb+dTv+dTm:.3f}C (p_u={p_u_arr[b]:.4f}W)")
        if b in (159, 214, 487, 588) and not is_tw:
            print(f"  {name} (pre-g) b={b}: T={t_amb+dTv+dTm:.3f}C (p_u={p_u_arr[b]:.4f}W)")

    # Wait: what if P_in for thermal is computed with a_vc using 1-step-ahead T_pred?
    # Look! At b=214 on Wf: pre-g T is ~140.0C! Check!
    # Now simulate closed-loop controller where:
    # - We advance T with p_act = p_unit * g_cur^2 (PRE-block gain!)
    # - Wait: let's also check what happens if we test BOTH with and without a 2nd-cut integral/re-trigger!
    ramp_lut = [0.5 * (1.0 - math.cos(math.pi * k / 160.0)) for k in range(160)]
    for mode in ["no_2nd_cut", "retrigger_tsoft"]:
        dTv = dTm = 0.0
        g_cur = 1.0; g_rs = 1.0; g_rt = 1.0; rpos = -1
        hard_done = False
        hard_blks = 0
        y_pred = array("f", [0.0]*N)
        for b in range(nblk):
            p_unit = p_u_arr[b]
            p_act = p_unit * g_cur * g_cur
            dTv = a_vc*dTv + (1.0-a_vc)*rth_vc*p_act
            dTm = a_mg*dTm + (1.0-a_mg)*rth_mg*p_act
            T = t_amb + dTv + dTm

            g_tgt = 1.0
            if T >= t_lim:
                if mode == "retrigger_tsoft" and hard_done and hard_blks > 120:
                    # 2nd hard cut: drop to sustainable target below T_soft!
                    p_allow = max((t_soft - t_amb - dTm) / rth_vc, 1e-6)
                    g_tgt = math.sqrt(min(p_allow / max(p_unit, 1e-9), 1.0))
                    hard_blks = 0
                else:
                    p_allow = max((t_hard - t_amb - dTm) / rth_vc, 1e-6)
                    g_eq = math.sqrt(min(p_allow / max(p_unit, 1e-9), 1.0))
                    g_tgt = g_cur + 0.50 * (g_eq - g_cur)
                    hard_done = True
            elif T >= t_soft:
                if hard_done: hard_blks += 1
                dt_s = T - t_soft
                g_tgt = math.exp(-0.0112 * (dt_s ** 1.52) / max(t_hard - t_soft, 1.0))
            else:
                if hard_done: hard_blks += 1

            if g_tgt < g_floor: g_tgt = g_floor

            if g_tgt < g_cur - 1e-9:
                g_rs = g_cur
                g_rt = max((0.99 * g_tgt) if T < t_lim else g_tgt, g_floor)
                rpos = 0
            else:
                rpos = -1
                if g_cur < g_tgt:
                    g_cur += alpha_slow * (g_tgt - g_cur)

            base = b*BS
            for k in range(BS):
                if rpos >= 0:
                    gt = g_rs + ramp_lut[rpos] * (g_rt - g_rs)
                    g_cur = gt
                    rpos += 1
                    if rpos >= 160:
                        rpos = -1; g_cur = g_rt
                else:
                    gt = g_cur
                y_pred[base+k] = y0[base+k] * gt

        rf = oracle.compare_f32(yr, y_pred)
        n_pre = int((2.0 if is_tw else 3.0) * SR)
        rp = oracle.compare_f32(array("f", yr[:n_pre]), array("f", y_pred[:n_pre]))
        # Check b_h1 of pred
        gp_arr = extract_bg(y_pred, y0, N)
        bh1_p = next((b for b in range(2, nblk) if gp_arr[b] < gp_arr[b-1] - 0.05), -1)
        bh2_p = next((b for b in range(max(2, bh1_p+30), nblk) if gp_arr[b] < gp_arr[b-1] - 0.02), -1) if bh1_p > 0 else -1
        print(f"  {name} [{mode:15s}]: FULL={rf['snr_db']:6.2f}dB (max={rf['max_abs']:.4f}) PRE={rp['snr_db']:6.2f}dB | bh1={bh1_p} bh2={bh2_p} (g_end={gp_arr[-1]:.4f} vs {gr[-1]:.4f})")
