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

def bark(f):
    return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)

N = 8192
rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(1, 320)}

def make_sig(bin_amps, pre_eq=True):
    frame = [0.0] * 640
    for k, amp in bin_amps.items():
        if amp <= 0.0: continue
        a = (amp / H_tw_mag[k]) if pre_eq else amp
        p = ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

print("=== 1. PINHOLE PROBE [5950..6050 Hz]: MEASURE EXACT SPREADING FUNCTION B(z_probe - z_masker) ===")
ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]
z0 = bark(6000.0)
v_ref = oracle_vinst(make_sig({80: 0.05}, pre_eq=True), ovs_pin)
print(f"  Pin at 6000 Hz (z={z0:.3f} Bark), masker=6000 Hz: v_inst = {v_ref:.2f} dB")
for k in [24, 32, 40, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104, 112, 128, 144]:
    f = k * 75.0
    v = oracle_vinst(make_sig({k: 0.05}, pre_eq=True), ovs_pin)
    dz = z0 - bark(f)
    print(f"  masker k={k:3d} ({f:5.0f} Hz, dz={dz:+6.3f} Bark): v={v:7.2f} dB, rel={v-v_ref:+7.2f} dB  (slope={(v-v_ref)/dz if abs(dz)>0.1 else 0:+6.2f} dB/Bark)")

print("\n=== 2. CHECK H_tw FREQUENCY RESPONSE VIA PINHOLE AT f0 (pre_eq=False vs H_tw_mag!) ===")
for k in [40, 48, 56, 60, 64, 72, 80, 96, 112, 128]:
    f = k * 75.0
    ovs = [("LSM", P2+5, f - 50.0), ("LSM", P2+6, f + 50.0)]
    v_elec = oracle_vinst(make_sig({k: 0.05}, pre_eq=False), ovs)
    v_acou = oracle_vinst(make_sig({k: 0.02}, pre_eq=True), ovs)
    htw = 20.0*math.log10(H_tw_mag[k])
    print(f"  f={f:5.0f} Hz (k={k:3d}): v_elec={v_elec:6.2f}, H_tw={htw:6.2f}, v_elec-H_tw={v_elec-htw:6.2f} | v_acou={v_acou:6.2f}")

print("\n=== 3. TONE vs NOISE IN SAME PINHOLE [5950..6050] vs WIDE [3000..10000] (SAME TOTAL POWER!) ===")
# Pinhole [5950..6050]: 1 tone at 6000 vs Flat94 (scaled to same total power vs same power per Bark)
A_tot = 0.05
v_pin_1 = oracle_vinst(make_sig({80: A_tot}, pre_eq=True), ovs_pin)
v_pin_9 = oracle_vinst(make_sig({k: A_tot/math.sqrt(9) for k in range(76, 85)}, pre_eq=True), ovs_pin)
v_pin_94 = oracle_vinst(make_sig({k: A_tot/math.sqrt(94) for k in range(40, 134)}, pre_eq=True), ovs_pin)
print(f"  Pinhole [5950..6050]: 1tone={v_pin_1:.2f}, 9bins(5.7..6.3k)={v_pin_9:.2f}, Flat94={v_pin_94:.2f}")

print("\n=== 4. AGGREGATION TEST: [3000..10000] WITH 1 QUIET SUBBAND (depth -6, -12, -20, -40 dB) ===")
A0 = 1e-2 / math.sqrt(94.0)
for name, quiet_range in [("Quiet k=40..50 (3.0..3.8k)", range(40,51)), ("Quiet k=100..133 (7.5..10k)", range(100,134))]:
    vals = []
    for d in [0, -6, -12, -20, -40]:
        sc = 10.0**(d/20.0)
        bins = {k: (sc*A0 if k in quiet_range else A0) for k in range(40, 134)}
        vals.append(f"{d}dB:{oracle_vinst(make_sig(bins, pre_eq=True)):.2f}")
    print(f"  {name:28s}: " + "  ".join(vals))
