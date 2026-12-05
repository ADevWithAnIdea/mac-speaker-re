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

def oracle_emask_trace(ch2_sig):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.001),("LSM",P2+8,0.001),("LSM",P2+27,15.0),("LSM",P2+28,75.0),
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

# Precompute H_tw_sq and windows
H_tw_sq = {}
COS = {}; SIN = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_sq[k] = (re*re + im*im) * tg * tg
    COS[k] = [math.cos(2*math.pi*k*n/640.0) for n in range(640)]
    SIN[k] = [math.sin(2*math.pi*k*n/640.0) for n in range(640)]

hann  = [0.5 - 0.5*math.cos(2*math.pi*n/640.0) for n in range(640)]
black = [0.42 - 0.5*math.cos(2*math.pi*n/640.0) + 0.08*math.cos(4*math.pi*n/640.0) for n in range(640)]
def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)
z_ks = [bark(k*75.0) for k in range(40, 134)]
S_sch = []
for i in range(94):
    row = [10.0**((15.81 + 7.5*((z_ks[i]-z_ks[j])+0.474) - 17.5*math.sqrt(1+((z_ks[i]-z_ks[j])+0.474)**2))/10.0) for j in range(94)]
    s = sum(row)
    S_sch.append([v/s for v in row])

def check_cap(cap):
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    ch2 = list(oracle.deinterleave(raw, 4)[2][:102400])
    or_inst = oracle_emask_trace(ch2)
    nb = len(ch2) // 256

    # Check exact firing blocks of Oracle (where or_inst jumps!)
    jumps = [b for b in range(5, 60) if abs(or_inst[b] - or_inst[b-1]) > 0.5]
    print(f"\n=== {cap}: first 15 Oracle update blocks: {jumps[:15]} ===")

    # Compute window frames aligned to hop phase: firing at sample 256 + 640*m -> block (256+640*m)//256
    # Actually let's check both init_cnt=0 and init_cnt=384 (fires at 256!)
    for init_cnt in [0, 384]:
        for win_name, w, wgain in [("rect", [1.0]*640, 1.0), ("hann", hann, 8.0/3.0), ("blackman", black, 1.0/0.3046)]:
            gm_arr = [-200.0]*nb; sfm_arr = [-200.0]*nb; sum_arr = [-200.0]*nb; sch_arr = [-200.0]*nb
            gm_nh = [-200.0]*nb
            buf = [0.0]*640; cnt = init_cnt
            cg = cs = csu = csc = cnh = -200.0
            for b in range(nb):
                blk = ch2[b*256:(b+1)*256]
                pos = 0
                while pos < 256:
                    take = min(640 - cnt, 256 - pos)
                    buf[cnt:cnt+take] = blk[pos:pos+take]
                    cnt += take; pos += take
                    if cnt == 640:
                        cnt = 0
                        P = []; Pr = []
                        for k in range(40, 134):
                            c = COS[k]; s = SIN[k]
                            re = sum(buf[n]*w[n]*c[n] for n in range(640))
                            im = sum(buf[n]*w[n]*s[n] for n in range(640))
                            pr = max((re*re+im*im)*(2.0/(640.0*640.0))*wgain, 1e-18)
                            Pr.append(pr)
                            P.append(max(pr * H_tw_sq[k], 1e-18))
                        cg  = sum(10*math.log10(v) for v in P)/94.0 + 10*math.log10(94.0) + 102.0
                        cnh = sum(10*math.log10(v) for v in Pr)/94.0 + 10*math.log10(94.0) + 102.0
                        csu = 10*math.log10(sum(P)) + 102.0
                        Ps  = [sum(S_sch[i][j]*P[j] for j in range(94)) for i in range(94)]
                        csc = 10*math.log10(min(Ps)*94.0) + 102.0
                        # SFM*sum? No, note sum*(gm/am) = 94*gm!
                gm_arr[b] = cg; sum_arr[b] = csu; sch_arr[b] = csc; gm_nh[b] = cnh
            # Find best lag in -2..+2
            best = None
            for nm, arr in [("gmean", gm_arr), ("gmean_noHtw", gm_nh), ("sum", sum_arr), ("sch_min", sch_arr)]:
                for lag in [-2, -1, 0, 1, 2]:
                    act = [b for b in range(15, nb-5) if or_inst[b] > -10.0]
                    diffs = sorted(arr[b+lag] - or_inst[b] for b in act)
                    bias = diffs[len(diffs)//2]
                    mae = sum(abs(arr[b+lag] - bias - or_inst[b]) for b in act)/len(act)
                    rmse = math.sqrt(sum((arr[b+lag] - bias - or_inst[b])**2 for b in act)/len(act))
                    mx = sum(arr[b+lag] for b in act)/len(act); my = sum(or_inst[b] for b in act)/len(act)
                    corr = sum((arr[b+lag]-mx)*(or_inst[b]-my) for b in act) / max(math.sqrt(sum((arr[b+lag]-mx)**2 for b in act)*sum((or_inst[b]-my)**2 for b in act)), 1e-12)
                    if best is None or rmse < best[0]:
                        best = (rmse, mae, corr, bias, nm, lag)
            print(f"  init={init_cnt:3d} {win_name:8s}: BEST={best[4]:11s} lag={best[5]:+d} | corr={best[2]:+.4f}, rmse={best[0]:5.2f} dB, mae={best[1]:5.2f} dB, bias={best[3]:+6.2f}")

for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    check_cap(cap)
