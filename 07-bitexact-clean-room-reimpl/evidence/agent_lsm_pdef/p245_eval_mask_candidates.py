import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]; cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_resp[i] for i in range(1024)]; tg = cfg2.tweeter_gain

rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0/z
    return abs((bv0 - bv0*zm1*zm1)/(1.0 + a1_c*zm1 + a2_c*zm1*zm1)) * cfg0.volts_full_scale
hv600 = hv_steady(600.0)

def oracle_emask_stock(ch2_sig):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    tr = []
    for b in range(N//256):
        i0, i1 = b*256 + 180, b*256 + 250
        den = sum(yu[k]**2 for k in range(i0,i1))
        if den < 1e-20: tr.append(-40.0); continue
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/den)) * 0.60 / 0.99
        tr.append(-40.0 + (v_est - 0.02) / 0.002)
    return tr

# Build test signals:
# 1. WN @ -42 dBFS (128 blocks)
rng = random.Random(42)
wn42 = [rng.gauss(0.0, 10**(-42/20.0)) for _ in range(128*256)]
# 2. WN @ -30 dBFS (128 blocks)
rng = random.Random(43)
wn30 = [rng.gauss(0.0, 10**(-30/20.0)) for _ in range(128*256)]
# 3. system_sounds_v100 (400 blocks)
raw_s = array.array("f"); raw_s.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32").read_bytes())
sys_ch2 = list(oracle.deinterleave(raw_s, 4)[2][:400*256])
# 4. music_synth_v100 (400 blocks)
raw_m = array.array("f"); raw_m.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32").read_bytes())
mus_ch2 = list(oracle.deinterleave(raw_m, 4)[2][:400*256])

or_wn42 = oracle_emask_stock(wn42)
or_wn30 = oracle_emask_stock(wn30)
or_sys  = oracle_emask_stock(sys_ch2)
or_mus  = oracle_emask_stock(mus_ch2)
print(f"Oracle stock steady: WN-42={sum(or_wn42[60:])/len(or_wn42[60:]):.2f} dB, WN-30={sum(or_wn30[60:])/len(or_wn30[60:]):.2f} dB")
print(f"Oracle stock max   : sys={max(or_sys[5:]):.2f} dB (>22: {sum(v>22 for v in or_sys[5:])}), mus={max(or_mus[5:]):.2f} dB (>22: {sum(v>22 for v in or_mus[5:])})")

# Precompute H_tw_sq, Hann, COS/SIN for 640-pt DFT k=40..133
H_tw_sq = {}
COS = {}; SIN = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_sq[k] = (re*re + im*im) * tg * tg
    COS[k] = [math.cos(2*math.pi*k*n/640.0) for n in range(640)]
    SIN[k] = [math.sin(2*math.pi*k*n/640.0) for n in range(640)]
hann = [0.5 - 0.5*math.cos(2*math.pi*n/640.0) for n in range(640)]
w_norm = sum(w*w for w in hann)
p_ref2 = 4e-10
scale_pa = 2.0 / (640.0 * w_norm * p_ref2)  # Check exact scale: 2 * |X|^2 / (N * sum(w^2) * p_ref^2)

def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)
z_ks = [bark(k*75.0) for k in range(40, 134)]
S_sch = []
for i in range(94):
    row = [10.0**((15.81 + 7.5*((z_ks[i]-z_ks[j])+0.474) - 17.5*math.sqrt(1+((z_ks[i]-z_ks[j])+0.474)**2))/10.0) for j in range(94)]
    s = sum(row)
    S_sch.append([v/s for v in row])

# Convolve ch2 with H_tw in frequency domain per hop (fast & identical to time-domain IR on stationary/smooth!)
# Actually use exact time-domain DFT with H_tw_sq (same as p241b!)
def sim_mask(ch2, est_name, cal_db, hop=640):
    nb = len(ch2) // 256
    dt_hop = hop / SR
    a_slow = math.exp(-dt_hop / cfg2.mask_attack_s)
    a_fast = math.exp(-dt_hop / (cfg2.mask_attack_fast_ms * 1e-3))
    a_rel  = math.exp(-dt_hop / cfg2.mask_release_s)
    rng_db = cfg2.mask_attack_range_db
    hyst   = 10.5
    e_sm = 0.0; e_sl = 0.0; e_prev = 0.0
    out = []
    # Sliding 640-sample buffer
    buf = [0.0]*640
    hop_cnt = hop - 256 if hop == 640 else 0
    for b in range(nb):
        blk = ch2[b*256:(b+1)*256]
        pos = 0
        while pos < 256:
            take = min(hop - hop_cnt, 256 - pos)
            buf = buf[take:] + blk[pos:pos+take]
            hop_cnt += take; pos += take
            if hop_cnt >= hop:
                hop_cnt = 0
                bw = [buf[n]*hann[n] for n in range(640)]
                P = []
                for k in range(40, 134):
                    c = COS[k]; s = SIN[k]
                    re = sum(bw[n]*c[n] for n in range(640))
                    im = sum(bw[n]*s[n] for n in range(640))
                    P.append(max((re*re + im*im) * H_tw_sq[k] * scale_pa, 1e-24))
                if est_name == "cur_bot75":
                    psort = sorted(P)
                    val = 10*math.log10(max(sum(psort[:70]), 1e-24)) + cal_db
                elif est_name == "gmean_94":
                    val = sum(10*math.log10(v) for v in P)/94.0 + 10*math.log10(94.0) + cal_db
                elif est_name == "gmean_bot75":
                    psort = sorted(P)[:70]
                    val = sum(10*math.log10(v) for v in psort)/70.0 + 10*math.log10(94.0) + cal_db
                elif est_name == "sch_gmean":
                    Ps = [sum(S_sch[i][j]*P[j] for j in range(94)) for i in range(94)]
                    val = sum(10*math.log10(v) for v in Ps)/94.0 + 10*math.log10(94.0) + cal_db
                elif est_name == "sch_min":
                    Ps = [sum(S_sch[i][j]*P[j] for j in range(94)) for i in range(94)]
                    val = 10*math.log10(min(Ps)*94.0) + cal_db
                elif est_name == "sch_p25":
                    Ps = sorted(sum(S_sch[i][j]*P[j] for j in range(94)) for i in range(94))
                    val = 10*math.log10(Ps[23]*94.0) + cal_db
                elif est_name == "bark7_gmean":
                    edges = [(0,6),(6,12),(12,20),(20,31),(31,46),(46,63),(63,94)]
                    b7 = [sum(P[a:c])/(c-a) for a,c in edges]
                    val = sum(10*math.log10(v) for v in b7)/7.0 + 10*math.log10(94.0) + cal_db
                elif est_name == "bark7_min":
                    edges = [(0,6),(6,12),(12,20),(20,31),(31,46),(46,63),(63,94)]
                    b7 = [sum(P[a:c])/(c-a) for a,c in edges]
                    val = 10*math.log10(min(b7)*94.0) + cal_db
                v_inst = max(val, -200.0)
                if v_inst > e_sm:
                    u = min(max((v_inst - e_sl)/rng_db, 0.0), 1.0)
                    ae = a_slow + u*(a_fast - a_slow)
                    e_sm = ae*e_sm + (1.0 - ae)*v_inst
                elif v_inst < e_sm - hyst:
                    e_sm = a_rel*e_sm + (1.0 - a_rel)*(v_inst + hyst)
                if v_inst > e_sl:
                    e_sl = a_slow*e_sl + (1.0 - a_slow)*v_inst
                elif v_inst < e_sl - hyst:
                    e_sl = a_rel*e_sl + (1.0 - a_rel)*(v_inst + hyst)
        out.append(e_prev)
        e_prev = e_sm
    return out

wn42_ref = sum(or_wn42[60:])/len(or_wn42[60:])
print("\n=== EVALUATE ALL 8 ESTIMATORS (CALIBRATED ON WN-42!) ON WN-42, WN-30, sys, mus ===")
for hop in [640, 256]:
    print(f"\n--- hop = {hop} samples ---")
    for nm in ["cur_bot75", "gmean_94", "gmean_bot75", "sch_gmean", "sch_min", "sch_p25", "bark7_gmean", "bark7_min"]:
        # Calibrate cal_db so WN-42 steady matches Oracle wn42_ref!
        t0 = sim_mask(wn42, nm, 0.0, hop)
        cal = wn42_ref - sum(t0[60:])/len(t0[60:])
        p_wn30 = sim_mask(wn30, nm, cal, hop)
        p_sys  = sim_mask(sys_ch2, nm, cal, hop)
        p_mus  = sim_mask(mus_ch2, nm, cal, hop)
        wn30_err = sum(p_wn30[60:])/len(p_wn30[60:]) - sum(or_wn30[60:])/len(or_wn30[60:])
        sys_max = max(p_sys[5:])
        sys_fp  = sum(v > 22.01 for v in p_sys[5:])
        # Music RMSE on active blocks (>22 dB in EITHER oracle or pred!)
        act_m = [b for b in range(10, 400) if or_mus[b] > 22.0 or p_mus[b] > 22.0]
        mus_rmse = math.sqrt(sum((max(p_mus[b],22.0) - max(or_mus[b],22.0))**2 for b in act_m)/max(len(act_m),1))
        mus_mae  = sum(abs(max(p_mus[b],22.0) - max(or_mus[b],22.0)) for b in act_m)/max(len(act_m),1)
        print(f"  {nm:13s} (cal={cal:+5.2f}): WN30_err={wn30_err:+5.2f} | sys_max={sys_max:5.1f} (FP>22:{sys_fp:3d}/395) | mus(>22) rmse={mus_rmse:5.2f} mae={mus_mae:5.2f} dB")
