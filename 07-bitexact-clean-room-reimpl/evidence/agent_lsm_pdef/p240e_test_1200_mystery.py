import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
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

def oracle_vinst(ch2_sig, extra_ovs=()):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.001),("LSM",P2+8,0.001),("LSM",P2+27,15.0),("LSM",P2+28,75.0),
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
ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]

print("=== 1. HOMOGENEITY TEST: SCALE 6k(0.005) + 1.2k(0.05) BY 0.5x, 1x, 2x, 4x ===")
for sc in [0.25, 0.5, 1.0, 2.0, 4.0]:
    s1 = [sc*0.005*math.cos(2*math.pi*6000*n/SR) for n in range(N)]
    s2 = [sc*(0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*1200*n/SR)) for n in range(N)]
    print(f"  scale={sc:4.2f} ({20*math.log10(sc):+6.2f} dB): 6k alone={oracle_vinst(s1, ovs_pin):6.2f}, 6k+1.2k={oracle_vinst(s2, ovs_pin):6.2f}")

print("\n=== 2. 1200 Hz ALONE vs 6k(0.005) + 1200 Hz(A) AS A SWEEPS 0..0.20 ===")
for a2 in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]:
    s_mix = [0.005*math.cos(2*math.pi*6000*n/SR) + a2*math.cos(2*math.pi*1200*n/SR) for n in range(N)]
    s_alo = [a2*math.cos(2*math.pi*1200*n/SR) for n in range(N)]
    print(f"  a2={a2:5.3f}: 6k+1.2k={oracle_vinst(s_mix, ovs_pin):7.2f} dB | 1.2k alone={oracle_vinst(s_alo, ovs_pin):7.2f} dB")

print("\n=== 3. DOES P2+29 (Bandwidth=2) MEAN '2 BARK' OR '2 ERB' OR '2 OCTAVES' OR '2 CHANNELS'? CHECK 6k+1.2k WITH [3k..10k]! ===")
for a2 in [0.0, 0.05, 0.20]:
    s_mix = [0.005*math.cos(2*math.pi*6000*n/SR) + a2*math.cos(2*math.pi*1200*n/SR) for n in range(N)]
    print(f"  [3k..10k] 6k(0.005)+1.2k({a2:.2f}): {oracle_vinst(s_mix):7.2f} dB")

print("\n=== 4. CHECK WHETHER ch0 (600 Hz) ITSELF IS MASKING ITSELF OR CROSS-CHANNEL! ===")
# Check P0+5/P0+6 (ch0's MaskBandMin/Max!) vs P2+5/P2+6!
s_6k = [0.05*math.cos(2*math.pi*6000*n/SR) for n in range(N)]
print("  ch2=6k(0.05), P2=[5950..6050], P0=default    :", oracle_vinst(s_6k, ovs_pin))
print("  ch2=6k(0.05), P2=[5950..6050], P0=[100..200] :", oracle_vinst(s_6k, ovs_pin + [("LSM", P0+5, 100.0), ("LSM", P0+6, 200.0)]))
print("  ch2=6k(0.05), P2=[100..200],   P0=[5950..6050]:", oracle_vinst(s_6k, [("LSM", P2+5, 100.0), ("LSM", P2+6, 200.0), ("LSM", P0+5, 5950.0), ("LSM", P0+6, 6050.0)]))
