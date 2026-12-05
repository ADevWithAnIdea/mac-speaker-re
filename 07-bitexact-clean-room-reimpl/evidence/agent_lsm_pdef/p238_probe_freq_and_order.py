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
    for b in range(N//256 - 16, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append((v_est - 0.02) / 0.005)
    return sum(vals)/len(vals)

H_tw_mag = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_mag[k] = math.hypot(re, im) * tg

print("H_tw_mag(dB) across 3..10kHz:", [(k*75, round(20*math.log10(H_tw_mag[k]), 1)) for k in range(40, 134, 10)])

N = 20480
rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(40, 134)}
A0 = 1e-2 / math.sqrt(94.0)

def make_sig(bin_amps, pre_eq=True):
    frame = [0.0] * 640
    for k, amp in bin_amps.items():
        if amp <= 0.0: continue
        a = (amp / H_tw_mag[k]) if pre_eq else amp
        p = ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

print("\n=== 1. FREQUENCY vs ORDER STATISTIC TEST (TwoLevel: LoQuiet vs HiQuiet vs Alternating!) ===")
for lbl, fn in [
    ("Flat94",              lambda i: A0),
    ("TwoLvl LoQuiet",      lambda i: 0.2*A0 if i < 47 else 1.4*A0),
    ("TwoLvl HiQuiet",      lambda i: 1.4*A0 if i < 47 else 0.2*A0),
    ("TwoLvl Alternating",  lambda i: 0.2*A0 if (i % 2 == 0) else 1.4*A0),
    ("TwoLvl 4-bin blocks", lambda i: 0.2*A0 if ((i//4) % 2 == 0) else 1.4*A0),
    ("TwoLvl 8-bin blocks", lambda i: 0.2*A0 if ((i//8) % 2 == 0) else 1.4*A0),
    ("TwoLvl 16-bin blks",  lambda i: 0.2*A0 if ((i//16) % 2 == 0) else 1.4*A0),
]:
    oe = oracle_emask(make_sig({40+i: fn(i) for i in range(94)}, pre_eq=True))
    print(f"  {lbl:22s}: Oracle E_mask = {oe:6.2f} dB")

print("\n=== 2. SINGLE-QUARTER BAND PROBE (put 24 bins in Q1, Q2, Q3, Q4 of [3..10kHz], and 1-bin-of-4 spaced!) ===")
for lbl, idxs in [
    ("Q1 (k=40..63,  3.0-4.7kHz)", range(0, 24)),
    ("Q2 (k=64..87,  4.8-6.5kHz)", range(24, 48)),
    ("Q3 (k=88..111, 6.6-8.3kHz)", range(48, 72)),
    ("Q4 (k=112..133,8.4-10kHz)",  range(72, 94)),
    ("Spaced every 4th (24 bins)", range(0, 94, 4)),
    ("Spaced every 2nd (47 bins)", range(0, 94, 2)),
]:
    bins = {40+i: A0 for i in idxs}
    oe = oracle_emask(make_sig(bins, pre_eq=True))
    print(f"  {lbl:28s} (M={len(idxs):2d}): Oracle E_mask = {oe:6.2f} dB")

print("\n=== 3. SAME TEST WITHOUT 1/H_tw pre-eq (equal ELECTRICAL amplitude = 1e-2/sqrt(94) per bin!) ===")
for lbl, idxs in [
    ("All 94 elec-flat",           range(0, 94)),
    ("Q1 (3.0-4.7kHz) elec-flat",  range(0, 24)),
    ("Q2 (4.8-6.5kHz) elec-flat",  range(24, 48)),
    ("Q3 (6.6-8.3kHz) elec-flat",  range(48, 72)),
    ("Q4 (8.4-10kHz)  elec-flat",  range(72, 94)),
]:
    bins = {40+i: 0.003 for i in idxs}
    oe = oracle_emask(make_sig(bins, pre_eq=False))
    print(f"  {lbl:28s}: Oracle E_mask = {oe:6.2f} dB")
