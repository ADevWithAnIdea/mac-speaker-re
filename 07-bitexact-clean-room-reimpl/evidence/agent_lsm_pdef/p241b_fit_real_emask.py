import sys, math, array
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

def oracle_emask_trace(ch2_sig, instant=True):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)]
    if instant:
        ovs += [("LSM",P2+7,0.001),("LSM",P2+8,0.001),("LSM",P2+27,15.0),("LSM",P2+28,75.0)]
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

# Precompute H_tw_sq[k] and DFT cos/sin for k=40..133 (94 bins!)
H_tw_sq = {}
COS = {}; SIN = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_sq[k] = (re*re + im*im) * tg * tg
    COS[k] = [math.cos(2*math.pi*k*n/640.0) for n in range(640)]
    SIN[k] = [math.sin(2*math.pi*k*n/640.0) for n in range(640)]

hann = [0.5 - 0.5*math.cos(2*math.pi*n/640.0) for n in range(640)]
def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)
z_ks = [bark(k*75.0) for k in range(40, 134)]

# Schroeder spreading matrix S_sch[i][j]
S_sch = []
for i in range(94):
    row = []
    for j in range(94):
        xs = (z_ks[i] - z_ks[j]) + 0.474
        B = 15.81 + 7.5*xs - 17.5*math.sqrt(1.0 + xs*xs)
        row.append(10.0**(B/10.0))
    s = sum(row)
    S_sch.append([v/s for v in row])

bark_edges = [(0,6), (6,12), (12,20), (20,31), (31,46), (46,63), (63,94)] # relative to k=40

NAMES = [
    "cur_bot75", "sum_all", "gmean_94", "p25_94", "p50_94",
    "bark7_min", "bark7_gmean", "bark7_p25",
    "sch_min", "sch_p25", "sch_gmean", "bark7_sch_min", "bark7_sch_gmean",
    "sfm_weighted", "hann_gmean_94", "hann_sch_min", "hann_sch_gmean",
    "noHtw_sch_min", "noHtw_gmean_94"
]

def eval_estimators(ch2_list, or_inst):
    nb = len(ch2_list) // 256
    preds = {nm: [-200.0]*nb for nm in NAMES}
    cur_vals = {nm: -200.0 for nm in NAMES}
    buf = [0.0]*640
    hop_cnt = 0
    for b in range(nb):
        blk = ch2_list[b*256:(b+1)*256]
        pos = 0
        while pos < 256:
            need = 640 - hop_cnt
            take = min(need, 256 - pos)
            buf[hop_cnt:hop_cnt+take] = blk[pos:pos+take]
            hop_cnt += take
            pos += take
            if hop_cnt == 640:
                hop_cnt = 0
                # Unwindowed DFT for k=40..133
                P_raw = []; P_ac = []
                for idx, k in enumerate(range(40, 134)):
                    c = COS[k]; s = SIN[k]
                    re = sum(buf[n]*c[n] for n in range(640))
                    im = sum(buf[n]*s[n] for n in range(640))
                    pr = (re*re + im*im) * (2.0 / (640.0*640.0))
                    P_raw.append(max(pr, 1e-18))
                    P_ac.append(max(pr * H_tw_sq[k], 1e-18))
                # Hann DFT
                bw = [buf[n]*hann[n] for n in range(640)]
                P_hn = []
                for k in range(40, 134):
                    c = COS[k]; s = SIN[k]
                    re = sum(bw[n]*c[n] for n in range(640))
                    im = sum(bw[n]*s[n] for n in range(640))
                    P_hn.append(max((re*re + im*im) * H_tw_sq[k] * (2.0/(640.0*640.0)) * (8.0/3.0), 1e-18))

                psort = sorted(P_ac)
                cur_vals["cur_bot75"] = 10*math.log10(sum(psort[:70])/70.0 * 94.0) + 102.0
                cur_vals["sum_all"]   = 10*math.log10(sum(P_ac)) + 102.0
                cur_vals["gmean_94"]  = sum(10*math.log10(v) for v in P_ac)/94.0 + 10*math.log10(94.0) + 102.0
                cur_vals["p25_94"]    = 10*math.log10(psort[23]*94.0) + 102.0
                cur_vals["p50_94"]    = 10*math.log10(psort[47]*94.0) + 102.0
                b7 = [sum(P_ac[a:c])/(c-a) for a,c in bark_edges]
                cur_vals["bark7_min"]   = 10*math.log10(min(b7)*94.0) + 102.0
                cur_vals["bark7_gmean"] = sum(10*math.log10(v) for v in b7)/7.0 + 10*math.log10(94.0) + 102.0
                cur_vals["bark7_p25"]   = 10*math.log10(sorted(b7)[1]*94.0) + 102.0

                Ps = [sum(S_sch[i][j]*P_ac[j] for j in range(94)) for i in range(94)]
                cur_vals["sch_min"]   = 10*math.log10(min(Ps)*94.0) + 102.0
                cur_vals["sch_p25"]   = 10*math.log10(sorted(Ps)[23]*94.0) + 102.0
                cur_vals["sch_gmean"] = sum(10*math.log10(v) for v in Ps)/94.0 + 10*math.log10(94.0) + 102.0
                b7s = [sum(Ps[a:c])/(c-a) for a,c in bark_edges]
                cur_vals["bark7_sch_min"]   = 10*math.log10(min(b7s)*94.0) + 102.0
                cur_vals["bark7_sch_gmean"] = sum(10*math.log10(v) for v in b7s)/7.0 + 10*math.log10(94.0) + 102.0

                gm = math.exp(sum(math.log(v) for v in P_ac)/94.0)
                am = sum(P_ac)/94.0
                cur_vals["sfm_weighted"] = 10*math.log10(sum(P_ac)*(gm/am)) + 102.0

                Phs = [sum(S_sch[i][j]*P_hn[j] for j in range(94)) for i in range(94)]
                cur_vals["hann_gmean_94"]  = sum(10*math.log10(v) for v in P_hn)/94.0 + 10*math.log10(94.0) + 102.0
                cur_vals["hann_sch_min"]   = 10*math.log10(min(Phs)*94.0) + 102.0
                cur_vals["hann_sch_gmean"] = sum(10*math.log10(v) for v in Phs)/94.0 + 10*math.log10(94.0) + 102.0

                Prs = [sum(S_sch[i][j]*P_raw[j] for j in range(94)) for i in range(94)]
                cur_vals["noHtw_sch_min"]  = 10*math.log10(min(Prs)*94.0) + 102.0
                cur_vals["noHtw_gmean_94"] = sum(10*math.log10(v) for v in P_raw)/94.0 + 10*math.log10(94.0) + 102.0
        for nm in NAMES:
            preds[nm][b] = cur_vals[nm]

    act = [b for b in range(10, nb) if or_inst[b] > -10.0]
    low = [b for b in range(10, nb) if or_inst[b] < 0.0]
    print(f"  Active blocks (or_inst > -10 dB): {len(act)}/{nb-10}")
    for nm in NAMES:
        arr = preds[nm]
        diffs = sorted(arr[b] - or_inst[b] for b in act)
        bias = diffs[len(diffs)//2]
        mae = sum(abs(arr[b] - bias - or_inst[b]) for b in act)/len(act)
        rmse = math.sqrt(sum((arr[b] - bias - or_inst[b])**2 for b in act)/len(act))
        # Pearson corr
        mx = sum(arr[b] for b in act)/len(act); my = sum(or_inst[b] for b in act)/len(act)
        num = sum((arr[b]-mx)*(or_inst[b]-my) for b in act)
        den = math.sqrt(sum((arr[b]-mx)**2 for b in act)*sum((or_inst[b]-my)**2 for b in act))
        corr = num / max(den, 1e-12)
        fp_max = max(arr[b] - bias for b in low) if low else -999
        print(f"  {nm:18s}: corr={corr:+.4f}, rmse={rmse:5.2f} dB, mae={mae:5.2f} dB, bias={bias:+6.2f}, max_on_quiet={fp_max:6.1f}")

for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    ch2 = list(oracle.deinterleave(raw, 4)[2][:102400])
    print(f"\n================ {cap} ================")
    or_inst = oracle_emask_trace(ch2, instant=True)
    eval_estimators(ch2, or_inst)
