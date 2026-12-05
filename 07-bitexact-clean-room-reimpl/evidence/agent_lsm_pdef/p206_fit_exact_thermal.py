import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)

def sim_and_score(ch_idx, freq, amp, t_heat, t_cool, rth_mag_ov=None):
    N_h = int(t_heat * SR) // 256 * 256
    N_c = int(t_cool * SR) // 256 * 256
    N = N_h + N_c
    x = array.array("f", [0.0] * (N * 4))
    w = 2.0 * math.pi * freq / SR
    for n in range(N_h): x[n*4 + ch_idx] = amp * math.sin(w * n)
    for n in range(N_h, N): x[n*4 + ch_idx] = 0.005 * math.sin(w * n)
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0)]
    if rth_mag_ov is not None:
        spkr = int(round(params[21504 + ch_idx]["val"]))
        ovs.append(("LSM", 18432 + spkr*1024 + 5, rth_mag_ov))
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[ch_idx]
    n_blks = N // 256
    g_or = []
    for b in range(n_blks):
        s0 = b * 256
        a = amp if s0 < N_h else 0.005
        ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256))/256.0)
        g_or.append(ry / (a / math.sqrt(2.0)))

    cc = st0.cfg_c.ch[ch_idx]
    yb = [cc.therm_y_b[k] for k in range(5)]; ya = [cc.therm_y_a[k] for k in range(5)]
    z = complex(math.cos(2*math.pi*freq/SR), math.sin(2*math.pi*freq/SR))
    zm = [1.0, 1/z, 1/(z*z), 1/(z*z*z), 1/(z*z*z*z)]
    re_y = (sum(yb[k]*zm[k] for k in range(5)) / sum(ya[k]*zm[k] for k in range(5))).real
    p_u_heat = 0.5 * (cc.volts_full_scale**2) * re_y * (amp**2)
    p_u_cool = 0.5 * (cc.volts_full_scale**2) * re_y * (0.005**2)
    rth_mag = cc.rth_mag if rth_mag_ov is None else rth_mag_ov
    return g_or, cc, p_u_heat, p_u_cool, rth_mag, N_h // 256

cases = [
    ("Tw 2-node", sim_and_score(2, 4000.0, 0.25, 3.0, 3.0)),
    ("Wf 2-node", sim_and_score(0, 1000.0, 0.85, 6.0, 2.0)),
    ("Tw 1-node", sim_and_score(2, 4000.0, 0.25, 4.7, 1.5, rth_mag_ov=0.0)),
]

# Test clean physics model:
# Track g_avg (smoothed g_cur with time constant k_tau * tau_vc, OR g_sq_avg)
# On hard crossing T_vc >= T_hard + T_headroom:
#   p_allow = (T_ref - T_amb - dT_mag) / Rth_vc  (where T_ref = T_hard or T_lim!)
#   g_eq = sqrt(p_allow / p_unit)
#   g_target_hard = g_avg * g_eq   (or g_cur + alpha*(g_avg*g_eq - g_cur))!
def eval_model(k_tau, use_sq, t_ref_frac, rel_hot_scale, step_alpha):
    dt = 256.0 / SR
    alpha_slow = 1.0 - math.exp(-math.log(100.0) * dt / 100.0)
    snrs = []
    details = []
    for name, (g_or, cc, p_h, p_c, rth_mag, b_h_end) in cases:
        dt_vc = 0.0; dt_mag = 0.0
        d_vc = math.exp(-dt / cc.tau_vc)
        d_mag = math.exp(-dt / cc.tau_mag)
        d_ga = math.exp(-dt / (k_tau * cc.tau_vc))
        g_cur = 1.0
        g_avg = 1.0
        t_soft = cc.temp_soft_limit; t_hard = cc.temp_hard_limit; t_lim = t_hard + cc.temp_headroom
        g_floor = 10.0 ** (-cc.max_temp_atten_db / 20.0)
        err2 = 0.0; sig2 = 0.0
        h_blks = []
        for b in range(len(g_or)):
            p_u = p_h if b < b_h_end else p_c
            p_act = p_u * g_cur * g_cur
            dt_vc = dt_vc * d_vc + cc.rth_vc * p_act * (1.0 - d_vc)
            dt_mag = dt_mag * d_mag + rth_mag * p_act * (1.0 - d_mag)
            t_vc = cc.ambient_c + dt_vc + dt_mag
            # Update g_avg (or g_sq_avg)
            if use_sq:
                g_avg = g_avg * d_ga + (g_cur * g_cur) * (1.0 - d_ga)
                ga_lin = math.sqrt(g_avg)
            else:
                g_avg = g_avg * d_ga + g_cur * (1.0 - d_ga)
                ga_lin = g_avg

            g_tgt = 1.0
            is_hard = False
            if t_vc >= t_lim:
                is_hard = True
                t_ref = t_hard + t_ref_frac * cc.temp_headroom
                p_allow = max((t_ref - cc.ambient_c - dt_mag) / max(cc.rth_vc, 0.1), 1e-6)
                g_eq = math.sqrt(min(p_allow / max(p_u, 1e-9), 1.0))
                g_want = ga_lin * g_eq
                g_tgt = g_cur + step_alpha * (g_want - g_cur)
                if not h_blks or b > h_blks[-1][0] + 10:
                    h_blks.append((b, round(g_cur, 3), round(g_want, 3)))
            elif t_vc >= t_soft:
                dt_s = t_vc - t_soft
                g_tgt = math.exp(-0.0024 - 0.0095 * (dt_s ** 1.52) / max(t_hard - t_soft, 1.0))
            if g_tgt < g_floor: g_tgt = g_floor

            if g_tgt < g_cur - 1e-9:
                g_cur = max(g_floor, 0.99 * g_tgt)
            elif g_cur < g_tgt:
                # Temperature-dependent SlowRel scale
                if t_vc >= t_soft:
                    rs = rel_hot_scale
                else:
                    frac_hot = max(0.0, (t_vc - (t_soft - 15.0)) / 15.0)
                    rs = 1.0 - (1.0 - rel_hot_scale) * frac_hot
                g_cur = g_cur + (alpha_slow * rs) * (g_tgt - g_cur)

            if b >= 10 and not (b_h_end <= b <= b_h_end + 2):
                err2 += (g_or[b] - g_cur) ** 2
                sig2 += g_or[b] ** 2
        snr = 10.0 * math.log10(sig2 / max(err2, 1e-12))
        snrs.append(snr)
        details.append(f"{name}={snr:5.2f}dB {h_blks[:3]}")
    return sum(snrs)/len(snrs), " | ".join(details)

best = (-1e9, None, "")
for k_tau in (0.7, 1.0, 1.3, 1.6, 2.0):
    for use_sq in (False, True):
        for t_ref_frac in (0.0, 0.5, 0.8, 1.0):
            for rel_hot in (0.35, 0.50, 0.65):
                for step_a in (0.55, 0.75, 1.0):
                    avg, det = eval_model(k_tau, use_sq, t_ref_frac, rel_hot, step_a)
                    if avg > best[0]:
                        best = (avg, (k_tau, use_sq, t_ref_frac, rel_hot, step_a), det)

print(f"BEST avg_gain_SNR={best[0]:.2f} dB params={best[1]}:\n  {best[2]}")
