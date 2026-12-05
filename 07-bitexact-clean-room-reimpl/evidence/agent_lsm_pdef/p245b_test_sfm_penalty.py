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

rng = random.Random(42); wn42 = [rng.gauss(0.0, 10**(-42/20.0)) for _ in range(128*256)]
rng = random.Random(43); wn30 = [rng.gauss(0.0, 10**(-30/20.0)) for _ in range(128*256)]
raw_s = array.array("f"); raw_s.frombytes((oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32").read_bytes())
sys_ch2 = list(oracle.deinterleave(raw_s, 4)[2][:400*256])
raw_m = array.array("f"); raw_m.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32").read_bytes())
mus_ch2 = list(oracle.deinterleave(raw_m, 4)[2][:400*256])

or_wn42 = oracle_emask_stock(wn42)
or_wn30 = oracle_emask_stock(wn30)
or_sys  = oracle_emask_stock(sys_ch2)
or_mus  = oracle_emask_stock(mus_ch2)
wn42_ref = sum(or_wn42[60:])/len(or_wn42[60:])
wn30_ref = sum(or_wn30[60:])/len(or_wn30[60:])

H_tw_sq = {}; COS = {}; SIN = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_sq[k] = (re*re + im*im) * tg * tg
    COS[k] = [math.cos(2*math.pi*k*n/640.0) for n in range(640)]
    SIN[k] = [math.sin(2*math.pi*k*n/640.0) for n in range(640)]
hann = [0.5 - 0.5*math.cos(2*math.pi*n/640.0) for n in range(640)]
w_norm = sum(w*w for w in hann)
scale_pa = 2.0 / (640.0 * w_norm * 4e-10)
def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)
z_ks = [bark(k*75.0) for k in range(40, 134)]
S_sch = []
for i in range(94):
    row = [10.0**((15.81 + 7.5*((z_ks[i]-z_ks[j])+0.474) - 17.5*math.sqrt(1+((z_ks[i]-z_ks[j])+0.474)**2))/10.0) for j in range(94)]
    s = sum(row); S_sch.append([v/s for v in row])

# Precompute per-hop raw P[94] for each signal ONCE!
def precompute_hops(ch2):
    nb = len(ch2) // 256
    hops_per_blk = [[] for _ in range(nb)]
    buf = [0.0]*640; hop_cnt = 384
    for b in range(nb):
        blk = ch2[b*256:(b+1)*256]; pos = 0
        while pos < 256:
            take = min(640 - hop_cnt, 256 - pos)
            buf = buf[take:] + blk[pos:pos+take]
            hop_cnt += take; pos += take
            if hop_cnt >= 640:
                hop_cnt = 0
                bw = [buf[n]*hann[n] for n in range(640)]
                P = []
                for k in range(40, 134):
                    c = COS[k]; s = SIN[k]
                    re = sum(bw[n]*c[n] for n in range(640))
                    im = sum(bw[n]*s[n] for n in range(640))
                    P.append(max((re*re + im*im) * H_tw_sq[k] * scale_pa, 1e-24))
                # Precompute features of P
                psort = sorted(P)
                gmean = sum(10*math.log10(v) for v in P)/94.0
                amean = 10*math.log10(sum(P)/94.0)
                sfm   = gmean - amean  # <= 0 dB!
                gb75  = sum(10*math.log10(v) for v in psort[:70])/70.0
                Ps = [sum(S_sch[i][j]*P[j] for j in range(94)) for i in range(94)]
                smin  = 10*math.log10(min(Ps))
                # Also Johnston tonality alpha = min(-sfm / 60, 1) -> penalty
                hops_per_blk[b].append((gmean + 10*math.log10(94.0), gb75 + 10*math.log10(94.0), smin + 10*math.log10(94.0), amean + 10*math.log10(94.0), sfm))
    return hops_per_blk

print("Precomputing hops...")
h_wn42 = precompute_hops(wn42)
h_wn30 = precompute_hops(wn30)
h_sys  = precompute_hops(sys_ch2)
h_mus  = precompute_hops(mus_ch2)

dt_hop = 640.0 / SR
a_slow = math.exp(-dt_hop / cfg2.mask_attack_s)
a_fast = math.exp(-dt_hop / (cfg2.mask_attack_fast_ms * 1e-3))
a_rel  = math.exp(-dt_hop / cfg2.mask_release_s)
rng_db = cfg2.mask_attack_range_db
hyst   = 10.5

def run_ode(hops, fn, cal):
    e_sm = 0.0; e_sl = 0.0; e_prev = 0.0; out = []
    for bh in hops:
        for feat in bh:
            v_inst = max(fn(feat) + cal, -200.0)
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
        out.append(e_prev); e_prev = e_sm
    return out

print("\n=== TEST SFM / TONALITY PENALTY COMBINATIONS ===")
for name, fn in [
    ("gmean + 0.0*sfm",   lambda f: f[0]),
    ("gmean + 0.4*sfm",   lambda f: f[0] + 0.4*f[4]),
    ("gmean + 0.6*sfm",   lambda f: f[0] + 0.6*f[4]),
    ("gmean + 0.8*sfm",   lambda f: f[0] + 0.8*f[4]),
    ("gmean + 1.0*sfm",   lambda f: f[0] + 1.0*f[4]),
    ("gb75  + 0.4*sfm",   lambda f: f[1] + 0.4*f[4]),
    ("gb75  + 0.6*sfm",   lambda f: f[1] + 0.6*f[4]),
    ("gb75  + 0.8*sfm",   lambda f: f[1] + 0.8*f[4]),
    ("sch_min + 0.5*sfm", lambda f: f[2] + 0.5*f[4]),
    ("sch_min + 0.8*sfm", lambda f: f[2] + 0.8*f[4]),
    ("sch_min + 1.0*sfm", lambda f: f[2] + 1.0*f[4]),
    ("sch_min + 1.3*sfm", lambda f: f[2] + 1.3*f[4]),
    ("sch_min + 1.6*sfm", lambda f: f[2] + 1.6*f[4]),
    ("sum + 1.5*sfm",     lambda f: f[3] + 1.5*f[4]),
    ("sum + 2.0*sfm",     lambda f: f[3] + 2.0*f[4]),
]:
    t0 = run_ode(h_wn42, fn, 0.0)
    cal = wn42_ref - sum(t0[60:])/len(t0[60:])
    p30  = run_ode(h_wn30, fn, cal)
    psys = run_ode(h_sys, fn, cal)
    pmus = run_ode(h_mus, fn, cal)
    e30 = sum(p30[60:])/len(p30[60:]) - wn30_ref
    smax = max(psys[5:]); sfp = sum(v > 22.01 for v in psys[5:])
    act = [b for b in range(10, 400) if or_mus[b] > 22.0 or pmus[b] > 22.0]
    mrmse = math.sqrt(sum((max(pmus[b],22.0)-max(or_mus[b],22.0))**2 for b in act)/len(act))
    mmae  = sum(abs(max(pmus[b],22.0)-max(or_mus[b],22.0)) for b in act)/len(act)
    print(f"  {name:18s} (cal={cal:+5.2f}): WN30={e30:+5.2f} | sys_max={smax:5.1f} (FP:{sfp:3d}) | mus(>22) rmse={mrmse:5.2f} mae={mmae:5.2f}")
