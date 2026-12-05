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
    for b in range(N//256 - 12, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append((v_est - 0.02) / 0.005)
    return sum(vals)/len(vals)

H_tw_mag = {}
for k in range(1, 320):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_mag[k] = max(math.hypot(re, im) * tg, 1e-6)

N = 16384
rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(1, 320)}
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

print("=== 1. SWEEP SINGLE 16-BIN BAND ACROSS 0..20 kHz (pre-eq'd acoustic A0 per bin) ===")
for k0 in [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 134, 160, 200]:
    oe = oracle_emask(make_sig({k: A0 for k in range(k0, k0+16)}, pre_eq=True))
    print(f"  k={k0:3d}..{k0+15:3d} ({k0*75:5d}..{(k0+15)*75:5d} Hz): Oracle E_mask = {oe:6.2f} dB")

print("\n=== 2. SWEEP UPPER CUTOFF FROM k=40 (k=40..k_hi) AND LOWER CUTOFF TO k=133 (k_lo..133) ===")
for k_hi in [50, 55, 60, 61, 62, 63, 64, 70, 80, 90, 100, 115, 133, 160, 200]:
    oe = oracle_emask(make_sig({k: A0 for k in range(40, k_hi+1)}, pre_eq=True))
    print(f"  k=40..{k_hi:3d} ({40*75}..{k_hi*75:5d} Hz, M={k_hi-39:3d}): Oracle E_mask = {oe:6.2f} dB")

print("\n=== 3. SWEEP LOWER CUTOFF (k_lo..133) ===")
for k_lo in [10, 20, 30, 35, 38, 39, 40, 41, 42, 45, 50, 55, 60, 62, 63, 64]:
    oe = oracle_emask(make_sig({k: A0 for k in range(k_lo, 134)}, pre_eq=True))
    print(f"  k={k_lo:2d}..133 ({k_lo*75:4d}..9975 Hz, M={134-k_lo:3d}): Oracle E_mask = {oe:6.2f} dB")

print("\n=== 4. QUARTER PAIRS & SINGLETONS (A0 per bin) ===")
Q = {1: range(40, 64), 2: range(64, 88), 3: range(88, 112), 4: range(112, 134)}
for lbl, ks in [
    ("Q1+Q2", list(Q[1])+list(Q[2])),
    ("Q1+Q3", list(Q[1])+list(Q[3])),
    ("Q1+Q4", list(Q[1])+list(Q[4])),
    ("Q2+Q3", list(Q[2])+list(Q[3])),
    ("Q2+Q4", list(Q[2])+list(Q[4])),
    ("Q3+Q4", list(Q[3])+list(Q[4])),
    ("Q2+Q3+Q4", list(Q[2])+list(Q[3])+list(Q[4])),
    ("Q1(1e-3)+Q2..Q4(1.0)", None),
]:
    if ks is None:
        bins = {k: (1e-3*A0 if k < 64 else A0) for k in range(40, 134)}
    else:
        bins = {k: A0 for k in ks}
    oe = oracle_emask(make_sig(bins, pre_eq=True))
    print(f"  {lbl:22s}: Oracle E_mask = {oe:6.2f} dB")

print("\n=== 5. TEST 1..30 SINGLE BINS AT k=40 + 48 + ... (spacing test!) ===")
for step in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]:
    ks = list(range(40, 134, step))
    oe = oracle_emask(make_sig({k: A0 for k in ks}, pre_eq=True))
    print(f"  step={step:2d} (M={len(ks):2d}, ks[:5]={ks[:5]}): Oracle E_mask = {oe:6.2f} dB")
