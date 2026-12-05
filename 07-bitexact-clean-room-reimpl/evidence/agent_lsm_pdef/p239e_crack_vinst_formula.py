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

def oracle_vinst(ch2_sig, extra_ovs=()):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.0001),("LSM",P2+8,0.0001),("LSM",P2+27,1.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vals = []
    for b in range(N//256 - 10, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append(-40.0 + (v_est - 0.02) / 0.002)
    return sum(vals)/len(vals)

H_tw_mag = {}
for k in range(1, 320):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_mag[k] = max(math.hypot(re, im) * tg, 1e-6)

N = 8192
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

print("=== 1. SINGLE-BIN SPIKE (+30 dB = 31.62x amp) ON TOP OF Flat94 AT DIFFERENT FREQ k ===")
base = oracle_vinst(make_sig({k: A0 for k in range(40, 134)}, pre_eq=True))
print(f"  Flat94 baseline: {base:.2f} dB")
for k_sp in [40, 48, 56, 60, 64, 72, 80, 90, 100, 112, 128]:
    bins = {k: (31.6228*A0 if k == k_sp else A0) for k in range(40, 134)}
    v = oracle_vinst(make_sig(bins, pre_eq=True))
    print(f"  spike at k={k_sp:3d} ({k_sp*75:5d} Hz): v_inst = {v:6.2f} dB (delta = {v-base:+6.2f} dB)")

print("\n=== 2. SINGLE-BIN SPIKE AMPLITUDE SWEEP AT k=90 (6750 Hz) ON TOP OF Flat94 ===")
for mult_db in [0, 6, 12, 18, 24, 30, 36, 42]:
    m = 10.0**(mult_db/20.0)
    bins = {k: (m*A0 if k == 90 else A0) for k in range(40, 134)}
    v = oracle_vinst(make_sig(bins, pre_eq=True))
    print(f"  spike +{mult_db:2d} dB at k=90: v_inst = {v:6.2f} dB (delta = {v-base:+6.2f} dB)")

print("\n=== 3. SINGLE TONE SWEEP WITH [MaskBandMin, MaskBandMax] = [6000..10000] (amp=0.05 elec) ===")
ovs_6_10 = [("LSM", P2+5, 6000.0), ("LSM", P2+6, 10000.0)]
for k in [64, 72, 80, 88, 96, 104, 112, 120, 128, 133, 144]:
    v = oracle_vinst(make_sig({k: 0.05}, pre_eq=False), ovs_6_10)
    print(f"  [6k..10k] 1 bin k={k:3d} ({k*75:5d} Hz): v_inst = {v:7.2f} dB  (H_tw={20*math.log10(H_tw_mag[k]):6.1f})")

print("\n=== 4. SINGLE TONE SWEEP WITH [3000..10000], AMP=0.20 (+12dB) pre_eq=True (equal ACOUSTIC!) ===")
for k in [36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 96, 112, 128, 133]:
    v = oracle_vinst(make_sig({k: 0.02}, pre_eq=True))
    print(f"  [3k..10k] 1 acoustic bin k={k:3d} ({k*75:5d} Hz): v_inst = {v:7.2f} dB")

print("\n=== 5. TEST BANDWIDTH ENUM 0, 1, 2, 3, 4 ON Flat94 AND 1tone(4200Hz) ===")
s_flat = make_sig({k: A0 for k in range(40, 134)}, pre_eq=True)
s_4200 = make_sig({56: 0.05}, pre_eq=False)
for bw in [0, 1, 2, 3, 4]:
    vf = oracle_vinst(s_flat, [("LSM", P2+29, float(bw))])
    vt = oracle_vinst(s_4200, [("LSM", P2+29, float(bw))])
    print(f"  Bandwidth={bw}: Flat94={vf:6.2f}, 1tone(4200Hz)={vt:6.2f}")

print("\n=== 6. DOES ch0 TONE FREQUENCY (200, 600, 1200, 2000 Hz) AFFECT v_inst?! ===")
# Quick check: compare 200 Hz vs 600 Hz on ch0 with Flat94 and Q1
for f0 in [200.0, 600.0, 1200.0]:
    hv = hv_steady(f0)
    x0 = [0.60/hv * math.sin(2*math.pi*f0*i/SR) for i in range(N)]; z = [0.0]*N
    s_q1 = make_sig({k: A0 for k in range(40, 64)}, pre_eq=True)
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", s_q1), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.0001),("LSM",P2+8,0.0001),("LSM",P2+27,1.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    vals = []
    for b in range(N//256 - 10, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append(-40.0 + (v_est - 0.02) / 0.002)
    print(f"  ch0 f0={f0:6.1f} Hz with Q1: v_inst = {sum(vals)/len(vals):6.2f} dB")
