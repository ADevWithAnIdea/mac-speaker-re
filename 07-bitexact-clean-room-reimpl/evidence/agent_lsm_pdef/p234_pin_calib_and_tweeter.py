import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps); cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_resp[i] for i in range(1024)]; tg = cfg2.tweeter_gain
hann = [0.5*(1 - math.cos(2*math.pi*i/640.0)) for i in range(640)]
wnorm = sum(w*w for w in hann)

# 1. Measure Oracle's EXACT steady E_mask on:
#    (A) p219 deterministic flat -30 dBFS noise (104 bins in 2.7-10.5 kHz)
#    (B) Gaussian WN @ -42 dBFS (seed=7, exact probe11 test!)
#    (C) Gaussian WN @ -30 dBFS (seed=7)
# Compare against our bot75_sum, bot75_gmean, median, etc. (WITHOUT any magic +14 offset!)
cfg0 = st0.cfg_c.ch[0]
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0/z
    return abs((bv0 - bv0*zm1*zm1)/(1.0 + a1_c*zm1 + a2_c*zm1*zm1)) * cfg0.volts_full_scale
hv600 = hv_steady(600.0)

def oracle_emask(ch2_sig):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),("LSM",P0+9,0.02),("LSM",P0+10,0.22),("LSM",P0+11,0.42),
           ("LSM",P0+12,0.0),("LSM",P0+13,40.0),("LSM",P0+14,80.0),("LSM",P0+15,120.0)]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vals = []
    for b in range(N//256 - 20, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append((v_est - 0.02) / 0.005)
    return sum(vals)/len(vals)

def our_raw_stats(ch2_sig):
    # Average over 20 640-sample frames near end
    N = len(ch2_sig)
    s_all = s_75 = s_g75 = s_med = 0.0; cnt = 0
    for start in range(N - 20*640, N - 640, 640):
        # Convolve pa
        pa = [sum(ch2_sig[start+i-k]*ir[k] for k in range(1024))*tg for i in range(640)]
        seg = [pa[i]*hann[i] for i in range(640)]
        pwrs = []
        for k in range(40, 134):
            re = sum(seg[n]*math.cos(2*math.pi*k*n/640.0) for n in range(640))
            im = sum(seg[n]*math.sin(2*math.pi*k*n/640.0) for n in range(640))
            pwrs.append(2.0*(re*re+im*im)/(640.0*wnorm*4e-10))
        pwrs.sort(); n75 = len(pwrs) - len(pwrs)//4
        s_all += 10*math.log10(sum(pwrs))
        s_75  += 10*math.log10(sum(pwrs[:n75]))
        s_g75 += sum(math.log10(max(p,1e-22)) for p in pwrs[:n75])/n75*10.0 + 10*math.log10(n75)
        s_med += 10*math.log10(pwrs[len(pwrs)//2]) + 10*math.log10(len(pwrs))
        cnt += 1
    return s_all/cnt, s_75/cnt, s_g75/cnt, s_med/cnt

N = 24000
rng2 = random.Random(42)
phases = [rng2.uniform(0, 2*math.pi) for _ in range(320)]
unit_noise = [sum(math.cos(2*math.pi*k*n/640.0 + phases[k]) for k in range(36, 140)) / math.sqrt(104*0.5) for n in range(640)]
s_flat = [10.0**(-30/20.0) * unit_noise[i % 640] for i in range(N)]
rng7 = random.Random(7)
s_wn42 = [10.0**(-42/20.0) * rng7.gauss(0.0, 1.0) for i in range(N)]
rng8 = random.Random(7)
s_wn30 = [10.0**(-30/20.0) * rng8.gauss(0.0, 1.0) for i in range(N)]

for lbl, sig in [("Flat -30dBFS", s_flat), ("WN -42dBFS", s_wn42), ("WN -30dBFS", s_wn30)]:
    oe = oracle_emask(sig)
    sa, s75, sg75, smed = our_raw_stats(sig)
    print(f"{lbl:14s}: Oracle={oe:5.2f} | raw_all={sa:5.2f}(diff={oe-sa:+5.2f}) raw_bot75={s75:5.2f}(diff={oe-s75:+5.2f}) gmean75={sg75:5.2f}(diff={oe-sg75:+5.2f}) med={smed:5.2f}(diff={oe-smed:+5.2f})")
