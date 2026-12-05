import sys, math, cmath, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")

# 1. Compare Backward-Euler vs ZOH vs Bilinear on Tweeter (4, 12, 16 kHz) & Woofer (100..20000 Hz)!
for name, base, freqs in [("Woofer", 6144, [100, 521, 1000, 5000, 10000, 15000, 20000]),
                          ("Tweeter", 7168, [1000, 4000, 8000, 12000, 16000, 20000])]:
    rdc = ps[base+1]["val"]; bl = ps[base+4]["val"]; mms = ps[base+5]["val"]*1e-3
    rms = ps[base+6]["val"]; kms = ps[base+7]["val"]
    rle2 = ps[base+15]["val"]; le = ps[base+16]["val"]; le2 = ps[base+17]["val"]
    def Ze(s):
        return rdc + (bl*bl*s)/(mms*s*s+rms*s+kms) + s*le + (s*le2*rle2)/(s*le2+rle2)
    print(f"=== {name}: Re(Yc) vs Re(Y_BE) vs Re(Y_bil) vs |Y_bil| ===")
    for f in freqs:
        w = 2*math.pi*f; z = cmath.exp(1j*w/SR)
        yc = 1.0/Ze(1j*w); ybe = 1.0/Ze(SR*(1-1/z)); ybil = 1.0/Ze(2*SR*(z-1)/(z+1))
        print(f"  f={f:5d}: Re(Yc)={yc.real:.5f}  Re(Y_BE)={ybe.real:.5f}  Re(Ybil)={ybil.real:.5f}  |Ybil|={abs(ybil):.5f}")

# 2. Simulate exact C thermal loop on TempOnly Woofer (1kHz@0.85) & TempOnly Tweeter (4kHz@0.25)
#    to find exact (t_ref, g_avg_thr, p_unit_scale) that hits BOTH Woofer b=214/595 AND Tweeter b=185/396!
st0 = Stage10bLSMPdef.from_lsm_params(ps)
c0 = st0.cfg_c.ch[0]; c2 = st0.cfg_c.ch[2]

ov_tmp = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
# Get Oracle gain curves for both Woofer (8s) and Tweeter (6s)!
Nt_tw = int(6.0 * SR); xtt = array.array("f", [0.0]*(Nt_tw*4))
for i in range(Nt_tw):
    xtt[i*4+0] = 0.01*math.sin(2*math.pi*1000*i/SR)
    xtt[i*4+2] = (0.25 if i < int(3*SR) else 0.01)*math.sin(2*math.pi*4000*i/SR)
ref_tw = oracle.deinterleave(oracle.run_box("LSM", xtt, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[2]

Nt_wf = int(8.0 * SR); xtw = array.array("f", [0.0]*(Nt_wf*4))
for i in range(Nt_wf):
    xtw[i*4+0] = (0.85 if i < int(6*SR) else 0.05)*math.sin(2*math.pi*1000*i/SR)
    xtw[i*4+2] = 0.01*math.sin(2*math.pi*4000*i/SR)
ref_wf = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[0]

def get_g_curve(sig, amp_hi, amp_lo, t_cut_s):
    nb = len(sig)//256; gs = []
    for b in range(nb):
        i0, i1 = b*256, (b+1)*256
        a = amp_hi if b*256 < int(t_cut_s*SR) else amp_lo
        gs.append(math.sqrt(sum(sig[k]**2 for k in range(i0,i1))/256) / (a/math.sqrt(2)))
    return gs

g_or_tw = get_g_curve(ref_tw, 0.25, 0.01, 3.0)
g_or_wf = get_g_curve(ref_wf, 0.85, 0.05, 6.0)

def sim_temp(cc, Y_val, amp_hi, amp_lo, t_cut_s, n_blk, tref_off, use_prev_g=False, g_thr=0.91, tau_m=0.55):
    dt = 256.0 / SR
    d_vc = math.exp(-dt / cc.tau_vc); d_mg = math.exp(-dt / cc.tau_mag)
    d_ga = math.exp(-dt / max(tau_m * cc.tau_vc, 0.05))
    alpha_slow = 1.0 - math.exp(-math.log(100.0) * dt / 100.0)
    g_floor = 10.0**(-cc.max_temp_atten_db / 20.0)
    dt_vc = dt_mg = 0.0
    g_cur = 1.0; g_tgt_ch = 1.0; ga1 = ga2 = 1.0; hstage = 0
    g_prev = 1.0
    gs = []
    for b in range(n_blk):
        amp = amp_hi if b*256 < int(t_cut_s*SR) else amp_lo
        p_unit = 0.5 * (amp * cc.volts_full_scale)**2 * Y_val
        g_app = (0.5*(g_prev + g_cur)) if use_prev_g else g_cur
        p_act = p_unit * g_app * g_app
        dt_vc = dt_vc * d_vc + cc.rth_vc * p_act * (1.0 - d_vc)
        dt_mg = dt_mg * d_mg + cc.rth_mag * p_act * (1.0 - d_mg)
        t_vc = cc.ambient_c + dt_vc + dt_mg
        t_soft = cc.temp_soft_limit; t_hard = cc.temp_hard_limit; t_lim = t_hard + cc.temp_headroom
        if hstage >= 1:
            ga1 = ga1*d_ga + g_app*(1.0 - d_ga)
            ga2 = ga2*d_ga + ga1*(1.0 - d_ga)
        else:
            ga1 = ga2 = 1.0
        g_tgt = 1.0; is_hard = False
        if t_vc >= t_lim:
            is_hard = True
            p_allow = max((t_hard + tref_off - cc.ambient_c - dt_mg) / cc.rth_vc, 1e-6)
            g_eq = math.sqrt(min(p_allow / max(p_unit, 1e-9), 1.0))
            if hstage == 1 and ga2 < g_thr:
                hstage = 2; g_tgt = ga2 * g_eq
            else:
                g_tgt = g_tgt_ch + 0.55 * (g_eq - g_tgt_ch)
                if hstage == 0: hstage = 1
        elif t_vc >= t_soft:
            g_tgt = math.exp(-0.0024 - 0.0095 * ((t_vc - t_soft)**1.52) / max(t_hard - t_soft, 1.0))
        if g_tgt < g_floor: g_tgt = g_floor
        if g_tgt < g_tgt_ch - 1e-9:
            g_tgt_ch = max(g_tgt if is_hard else 0.99*g_tgt, g_floor)
        elif g_tgt_ch < g_tgt:
            rs = (0.30 if hstage >= 2 else 0.72) if t_vc >= t_soft else (1.0 - 0.50*max(0.0, (t_vc-(t_soft-15.0))/15.0)) * (0.65 if (hstage>=2 and t_vc>t_soft-20.0) else 1.0)
            g_tgt_ch = g_tgt_ch + (alpha_slow * rs) * (g_tgt - g_tgt_ch)
        # Ramp 160 samples from g_cur -> g_tgt_ch -> mean gain over 256 samples ~ 0.3125*g_cur + 0.6875*g_tgt_ch if attacking
        g_prev = g_cur
        if g_tgt_ch < g_cur - 1e-9:
            g_blk = math.sqrt((80*g_cur**2 + 176*g_tgt_ch**2)/256.0)
            g_cur = g_tgt_ch
        else:
            g_cur = g_tgt_ch
            g_blk = g_cur
        gs.append(g_blk)
    return gs

def g_snr(ref, got):
    return 10*math.log10(sum(r*r for r in ref[5:])/max(sum((r-g)**2 for r,g in zip(ref[5:], got[5:])), 1e-30))

print("\n=== SWEEP JOINT THERMAL SETTINGS ON WOOFER (1kHz) & TWEETER (4kHz) ===")
for lbl, y_wf, y_tw, tref, upg, gthr in [
    ("ZOH_cur (tref=0.62, g_cur)",   0.24559, 0.28882, 0.62, False, 0.91),
    ("ZOH (tref=0.62, mid_g)",       0.24559, 0.28882, 0.62, True,  0.91),
    ("ZOH (tref=0.50, mid_g)",       0.24559, 0.28882, 0.50, True,  0.91),
    ("ZOH (tref=0.45, mid_g)",       0.24559, 0.28882, 0.45, True,  0.91),
    ("ZOH (tref=0.40, mid_g)",       0.24559, 0.28882, 0.40, True,  0.91),
    ("ZOH (tref=0.68, g_cur)",       0.24559, 0.28882, 0.68, False, 0.91),
    ("ZOH (tref=0.55, g_cur)",       0.24559, 0.28882, 0.55, False, 0.91),
    ("BE  (tref=0.62, mid_g)",       0.24495, 0.28969, 0.62, True,  0.91),
    ("BE  (tref=0.50, mid_g)",       0.24495, 0.28969, 0.50, True,  0.91),
    ("BIL (tref=0.62, g_cur)",       0.24567, 0.29032, 0.62, False, 0.91),
    ("BIL (tref=0.50, mid_g)",       0.24567, 0.29032, 0.50, True,  0.91),
    ("Y_exact (0.2464, 0.2903) m",   0.24643, 0.29032, 0.50, True,  0.91),
    ("Y_exact (0.2464, 0.2903) c",   0.24643, 0.29032, 0.62, False, 0.91),
]:
    gw = sim_temp(c0, y_wf, 0.85, 0.05, 6.0, len(g_or_wf), tref, upg, gthr)
    gt = sim_temp(c2, y_tw, 0.25, 0.01, 3.0, len(g_or_tw), tref, upg, gthr)
    # Find b_hard (first block where g < 0.90)
    bhw = next((b for b,v in enumerate(gw) if v < 0.90), -1)
    bht = next((b for b,v in enumerate(gt) if v < 0.90), -1)
    print(f"  {lbl:30s}: WF={g_snr(g_or_wf, gw):5.2f}dB (bh={bhw},or=214) | TW={g_snr(g_or_tw, gt):5.2f}dB (bh={bht},or=185)")
