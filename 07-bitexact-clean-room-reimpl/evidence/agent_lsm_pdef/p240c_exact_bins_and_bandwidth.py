import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_pdef(ps) if hasattr(Stage10bLSMPdef, "from_lsm_pdef") else Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]; cfg2 = st0.cfg_c.ch[2]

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

N = 8192
rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(1, 320)}

def make_sig(bin_amps):
    frame = [0.0] * 640
    for k, a in bin_amps.items():
        if a <= 0.0: continue
        p = ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

print("=== 1. EXACT QUANTIZATION STEP OF MaskBandMax (MaskBandMin=5950, signal=1tone 6000 Hz) ===")
s1 = make_sig({80: 0.05})
for fmax in range(6000, 6801, 50):
    v = oracle_vinst(s1, [("LSM", P2+5, 5950.0), ("LSM", P2+6, float(fmax))])
    print(f"  [5950..{fmax:4d}]: v = {v:7.3f} dB")

print("\n=== 2. EXPAND BANDWIDTH AROUND k=80 (6000 Hz) IN PINHOLE [5950..6050] (0.005/bin) ===")
ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]
for M in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 40]:
    bins = {k: 0.005 for k in range(80-M, 80+M+1)}
    v = oracle_vinst(make_sig(bins), ovs_pin)
    print(f"  M={M:2d} (k={80-M:3d}..{80+M:3d}, {(80-M)*75:4d}..{(80+M)*75:4d} Hz, {2*M+1:2d} bins): v = {v:7.2f} dB")

print("\n=== 3. 1tone(6000) 0.005 + 1tone(f2) 0.05 IN PINHOLE [5950..6050] ===")
for k2 in [16, 32, 40, 56, 72, 88, 104, 120, 160, 200]:
    v = oracle_vinst(make_sig({80: 0.005, k2: 0.05}), ovs_pin)
    print(f"  6000Hz(0.005) + {k2*75:5d}Hz(0.05): v = {v:7.2f} dB")
