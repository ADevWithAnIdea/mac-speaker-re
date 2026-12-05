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

def make_sig(bin_amps, pre_eq=True, zero_phase=False):
    frame = [0.0] * 640
    for k, amp in bin_amps.items():
        if amp <= 0.0: continue
        a = (amp / H_tw_mag[k]) if pre_eq else amp
        p = 0.0 if zero_phase else ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

print("=== 1. PHASE INVARIANCE TEST (random phase vs zero phase!) ===")
s_rand = make_sig({k: A0 for k in range(40, 134)}, pre_eq=True, zero_phase=False)
s_zero = make_sig({k: A0 for k in range(40, 134)}, pre_eq=True, zero_phase=True)
print(f"  Flat94 random phase: {oracle_vinst(s_rand):.3f} dB")
print(f"  Flat94 zero   phase: {oracle_vinst(s_zero):.3f} dB")
# Also shift Flat94 by 137 samples!
s_shft = s_rand[137:] + s_rand[:137]
print(f"  Flat94 shift +137  : {oracle_vinst(s_shft):.3f} dB")

print("\n=== 2. SINGLE TONE HIGH AMPLITUDE (amp=0.20 acoustic!) ACROSS [3k..10k] ===")
for k in [36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 96, 112, 128, 133]:
    v = oracle_vinst(make_sig({k: 0.20}, pre_eq=True))
    print(f"  1 tone k={k:3d} ({k*75:5d} Hz): v_inst = {v:7.2f} dB")

print("\n=== 3. SINGLE TONE AT DIFFERENT [MaskBandMin, MaskBandMax] (amp=0.20 acoustic!) ===")
for fmin, fmax in [(2000, 8000), (3000, 6000), (4000, 8000), (3000, 12000)]:
    ovs = [("LSM", P2+5, float(fmin)), ("LSM", P2+6, float(fmax))]
    pts = []
    for f in range(fmin, fmax+1, 500):
        k = int(round(f/75.0))
        v = oracle_vinst(make_sig({k: 0.20}, pre_eq=True), ovs)
        pts.append(f"{k*75}:{v:.1f}")
    print(f"  [{fmin}..{fmax}]: " + "  ".join(pts))

print("\n=== 4. TWO EQUAL TONES (k1=52=3900Hz, k2=varied) amp=0.10 acoustic each ===")
for k2 in [53, 56, 60, 64, 72, 80, 96, 112, 128]:
    v = oracle_vinst(make_sig({52: 0.10, k2: 0.10}, pre_eq=True))
    print(f"  k1=52(3900) + k2={k2:3d}({k2*75:4d}Hz): v_inst = {v:7.2f} dB")

print("\n=== 5. TWO EQUAL TONES (k1=80=6000Hz, k2=112=8400Hz) vs 3,4,8,16 SPACED TONES ===")
for m in [1, 2, 3, 4, 6, 8, 12, 16, 24, 47, 94]:
    ks = [40 + int(i * 93 / max(m-1, 1)) for i in range(m)] if m > 1 else [86]
    # Keep TOTAL acoustic power constant (= 0.01^2)!!
    a = 0.01 / math.sqrt(m)
    v = oracle_vinst(make_sig({k: a for k in ks}, pre_eq=True))
    print(f"  M={m:2d} evenly spaced tones (const total power!): v_inst = {v:7.2f} dB")
