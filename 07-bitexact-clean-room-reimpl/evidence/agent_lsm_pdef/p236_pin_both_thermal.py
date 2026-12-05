import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
          ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0)]

# Get Oracle gain curves g_or[b] for BOTH Tweeter (4kHz@0.25, 3s+3s) and Woofer (1kHz@0.85, 6s+2s)!
def get_oracle_g(Nt, ch, make_fn):
    x = array.array("f", [0.0]*(Nt*4))
    for i in range(Nt):
        v0, v2 = make_fn(i)
        x[i*4+0] = v0; x[i*4+2] = v2
    yu = oracle.deinterleave(oracle.run_box("LSM", x, 4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[ch]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, 4, block_size=512, protection="default", overrides=ov_tmp), 4)[ch]
    gs = []
    for b in range(Nt // 256):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        gs.append(ro / max(ru, 1e-12))
    return gs

g_tw = get_oracle_g(int(6.0*SR), 2, lambda i: (0.01*math.sin(2*math.pi*1000*i/SR), (0.25 if i<int(3*SR) else 0.01)*math.sin(2*math.pi*4000*i/SR)))
g_wf = get_oracle_g(int(8.0*SR), 0, lambda i: ((0.85 if i<int(6*SR) else 0.05)*math.sin(2*math.pi*1000*i/SR), 0.01*math.sin(2*math.pi*4000*i/SR)))

st0 = Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp)
c_wf = st0.cfg_c.ch[0]; c_tw = st0.cfg_c.ch[2]

def eval_y_abs(c, freq):
    z = complex(math.cos(2*math.pi*freq/SR), math.sin(2*math.pi*freq/SR))
    zm = 1.0/z
    num = sum(c.therm_y_b[k]*(zm**k) for k in range(5))
    den = sum(c.therm_y_a[k]*(zm**k) for k in range(5))
    return abs(num / den), (num / den).real

y_tw_abs, y_tw_re = eval_y_abs(c_tw, 4000.0)
y_wf_abs, y_wf_re = eval_y_abs(c_wf, 1000.0)
print(f"Tweeter 4kHz: |Y|={y_tw_abs:.6f}, Re(Y)={y_tw_re:.6f}")
print(f"Woofer  1kHz: |Y|={y_wf_abs:.6f}, Re(Y)={y_wf_re:.6f}")

# Fast exact block-level simulator of our C Step C thermal loop (matches C to <1e-5!)
dt = 256.0 / SR
alpha_slow = 1.0 - math.exp(-math.log(100.0) * dt / 100.0)
def sim_thermal(c, n_blk, heat_blks, amp_hi, amp_lo, y_eff, t_ref_off, soft_a, soft_b, use_rms_mode, rel_s1=0.72, avg_tau_m=0.55):
    vfs = c.volts_full_scale
    g_floor = 10.0**(-c.max_temp_atten_db / 20.0)
    d_vc = math.exp(-dt / c.tau_vc); d_mag = math.exp(-dt / c.tau_mag)
    d_ga = math.exp(-dt / max(avg_tau_m * c.tau_vc, 0.05))
    dt_vc = dt_mag = 0.0
    g_cur_ch = 1.0; g_temp_cur = 1.0; g_prev_rms = 1.0
    g_avg1 = g_avg2 = 1.0; hard_stage = 0
    out_g = []
    for b in range(n_blk):
        amp = amp_hi if b < heat_blks else amp_lo
        p_unit = 0.5 * (amp * vfs)**2 * y_eff
        g_app = g_prev_rms if use_rms_mode else g_temp_cur
        p_act = p_unit * g_app * g_app
        dt_vc = dt_vc * d_vc + c.rth_vc * p_act * (1.0 - d_vc)
        dt_mag = dt_mag * d_mag + c.rth_mag * p_act * (1.0 - d_mag)
        t_vc = c.ambient_c + dt_vc + dt_mag
        if hard_stage >= 1:
            g_avg1 = g_avg1 * d_ga + g_app * (1.0 - d_ga)
            g_avg2 = g_avg2 * d_ga + g_avg1 * (1.0 - d_ga)
        t_soft, t_hard, t_lim = c.temp_soft_limit, c.temp_hard_limit, c.temp_hard_limit + c.temp_headroom
        g_tgt = 1.0; is_hard = 0
        if t_vc >= t_lim:
            is_hard = 1
            t_ref = t_hard + t_ref_off
            p_allow = max((t_ref - c.ambient_c - dt_mag) / max(c.rth_vc, 0.1), 1e-6)
            g_eq = math.sqrt(min(p_allow / max(p_unit, 1e-9), 1.0))
            if hard_stage == 1 and g_avg2 < 0.91:
                hard_stage = 2
                g_tgt = g_avg2 * g_eq
            else:
                g_tgt = g_cur_ch + 0.55 * (g_eq - g_cur_ch)
                if hard_stage == 0: hard_stage = 1
        elif t_vc >= t_soft:
            g_tgt = math.exp(-soft_a - soft_b * ((t_vc - t_soft)**1.52) / max(t_hard - t_soft, 1.0))
        if g_tgt < g_floor: g_tgt = g_floor
        if g_tgt < g_cur_ch - 1e-9:
            t_next = g_tgt if is_hard else 0.99 * g_tgt
            if t_next < g_floor: t_next = g_floor
            g_cur_ch = t_next
        elif g_cur_ch < g_tgt:
            if t_vc >= t_soft: rel_scale = 0.30 if hard_stage >= 2 else rel_s1
            else:
                fh = max(0.0, (t_vc - (t_soft - 15.0)) / 15.0)
                rel_scale = 1.0 - 0.50 * fh
                if hard_stage >= 2 and t_vc > t_soft - 20.0: rel_scale *= 0.65
            g_cur_ch = g_cur_ch + (alpha_slow * rel_scale) * (g_tgt - g_cur_ch)
            if g_cur_ch > 1.0 - 1e-7 and t_vc < t_soft - 5.0: g_cur_ch = 1.0; hard_stage = 0
        # Ramp over 160/256 samples if attacking
        if g_cur_ch < g_temp_cur - 1e-6:
            # exact RMS of 160-samp cosine ramp + 96-samp hold
            s2 = 0.0
            for k in range(256):
                frac = 0.5*(1 - math.cos(math.pi*(k+1)/160.0)) if k < 160 else 1.0
                gt = g_temp_cur + frac*(g_cur_ch - g_temp_cur)
                s2 += gt*gt
            g_prev_rms = math.sqrt(s2 / 256.0)
            g_temp_cur = g_cur_ch
        else:
            g_temp_cur = g_cur_ch
            g_prev_rms = g_cur_ch
        out_g.append(g_prev_rms)
    return out_g

def g_snr(ref, pred, heat_blks, amp_hi, amp_lo):
    sp = ep = 0.0
    for b, (r, p) in enumerate(zip(ref, pred)):
        if b < 5: continue
        w = (amp_hi if b < heat_blks else amp_lo) ** 2
        sp += w * r * r; ep += w * (r - p) ** 2
    return 10.0 * math.log10(sp / max(ep, 1e-30))

best = []
for use_rms in (False, True):
    for y_mode in ("abs", "re"):
        ytw = y_tw_abs if y_mode == "abs" else y_tw_re
        ywf = y_wf_abs if y_mode == "abs" else y_wf_re
        for t_ref_off in (0.35, 0.40, 0.44, 0.48, 0.52):
            for soft_b in (0.0090, 0.0093, 0.0095):
                for rel_s1 in (0.60, 0.72, 0.85):
                    p_tw = sim_thermal(c_tw, len(g_tw), int(3*SR)//256, 0.25, 0.01, ytw, t_ref_off, 0.0022, soft_b, use_rms, rel_s1)
                    p_wf = sim_thermal(c_wf, len(g_wf), int(6*SR)//256, 0.85, 0.05, ywf, t_ref_off, 0.0022, soft_b, use_rms, rel_s1)
                    s_tw = g_snr(g_tw, p_tw, int(3*SR)//256, 0.25, 0.01)
                    s_wf = g_snr(g_wf, p_wf, int(6*SR)//256, 0.85, 0.05)
                    best.append((min(s_tw, s_wf), s_tw + s_wf, s_tw, s_wf, use_rms, y_mode, t_ref_off, soft_b, rel_s1))
best.sort(reverse=True)
for r in best[:10]:
    print(f"min={r[0]:5.2f} | TW={r[2]:5.2f} dB, WF={r[3]:5.2f} dB | rms={str(r[4]):5s} y={r[5]:3s} tref={r[6]:.2f} sb={r[7]:.4f} rs1={r[8]:.2f}")
