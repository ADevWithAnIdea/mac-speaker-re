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

def make_sig(bin_amps, pre_eq=False):
    frame = [0.0] * 640
    for k, amp in bin_amps.items():
        if amp <= 0.0: continue
        a = (amp / H_tw_mag[k]) if pre_eq else amp
        p = ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]

print("=== 1. PINHOLE [5950..6050] KILLER TESTS (pre_eq=False, pure elec!) ===")
for lbl, bins in [
    ("1tone(6000) amp=0.05",                 {80: 0.05}),
    ("1tone(6000) amp=0.005 (-20dB)",        {80: 0.005}),
    ("1tone(6000) amp=0.005 + 1tone(3k)0.05",{80: 0.005, 40: 0.05}),
    ("1tone(6000) amp=0.005 + 1tone(9k)0.05",{80: 0.005, 120: 0.05}),
    ("Flat94 (0.005/bin, total~0.048)",      {k: 0.005 for k in range(40, 134)}),
    ("Flat94 MINUS k=80 (zero at 6k!)",      {k: 0.005 for k in range(40, 134) if k != 80}),
    ("Flat94 MINUS k=78..82 (5 bins zero)",  {k: 0.005 for k in range(40, 134) if not (78<=k<=82)}),
    ("Flat94 MINUS k=74..86 (13 bins zero)", {k: 0.005 for k in range(40, 134) if not (74<=k<=86)}),
    ("Only k=79,80,81 (0.005/bin)",          {k: 0.005 for k in (79,80,81)}),
    ("Only k=76..84 (0.005/bin)",            {k: 0.005 for k in range(76,85)}),
]:
    v = oracle_vinst(make_sig(bins, pre_eq=False), ovs_pin)
    print(f"  {lbl:38s}: v_inst = {v:7.2f} dB")

print("\n=== 2. CHECK H_tw TRUNCATION: COMPARE v_elec(f) IN PINHOLE vs DFT OF ir[:L] FOR L=64,128,256,512,640,1024 ===")
ks = [40, 48, 56, 60, 64, 72, 80, 96, 112, 128]
ve = []
for k in ks:
    f = k * 75.0
    v = oracle_vinst(make_sig({k: 0.05}, pre_eq=False), [("LSM", P2+5, f-50.0), ("LSM", P2+6, f+50.0)])
    ve.append(v)
print("  Oracle v_elec:", [round(x, 2) for x in ve])
for L in [16, 32, 64, 128, 256, 512, 640, 1024]:
    hs = []
    for k in ks:
        re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(L))
        im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(L))
        hs.append(20*math.log10(max(math.hypot(re, im)*tg, 1e-9)))
    diffs = [ve[i] - hs[i] for i in range(len(ks))]
    m = sum(diffs)/len(diffs)
    sd = math.sqrt(sum((d-m)**2 for d in diffs)/len(diffs))
    print(f"  ir[:{L:4d}] std(v_elec - H) = {sd:5.2f} dB | diffs: {[round(d-m, 1) for d in diffs]}")

# Also check flat (no H_tw at all!)
m0 = sum(ve)/len(ve)
sd0 = math.sqrt(sum((x-m0)**2 for x in ve)/len(ve))
print(f"  NO H_tw    std(v_elec)     = {sd0:5.2f} dB | diffs: {[round(x-m0, 1) for x in ve]}")

print("\n=== 3. CHECK P2+5 / P2+6 ON 1TONE(6000) AS BANDWIDTH WIDENS FROM 100 Hz -> 7000 Hz ===")
for bw in [100, 200, 400, 800, 1600, 3000, 5000, 7000]:
    fmin = max(500.0, 6000.0 - bw/2.0)
    fmax = 6000.0 + bw/2.0
    v1 = oracle_vinst(make_sig({80: 0.05}, pre_eq=False), [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    vf = oracle_vinst(make_sig({k: 0.005 for k in range(40, 134)}, pre_eq=False), [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    print(f"  bw={bw:4d} Hz [{fmin:5.0f}..{fmax:5.0f}]: 1tone(6k)={v1:7.2f}, Flat94(0.005)={vf:7.2f}, diff={vf-v1:+6.2f} dB")
