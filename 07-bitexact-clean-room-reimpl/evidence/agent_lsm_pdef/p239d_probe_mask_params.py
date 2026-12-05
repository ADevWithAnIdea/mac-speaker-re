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
    # MaskAttack/Release are in SECONDS! Set 0.0001s (0.1ms) for instant steady state!
    # Also set ch2 v_lim huge (100.0) so ch2 is NEVER velocity-limited!
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.0001),("LSM",P2+8,0.0001),("LSM",P2+27,1.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)] + list(extra_ovs)
    yu_all = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)
    yo_all = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)
    yu, yo = yu_all[0], yo_all[0]
    y2_rat = math.sqrt(sum(v*v for v in yo_all[2][2048:]) / max(sum(v*v for v in yu_all[2][2048:]), 1e-30))
    vals = []
    for b in range(N//256 - 10, N//256 - 2):
        i0, i1 = b*256 + 180, b*256 + 250
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1)))) * 0.60 / 0.99
        vals.append(-40.0 + (v_est - 0.02) / 0.002)
    return sum(vals)/len(vals), y2_rat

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

print("=== 1. TRUE INSTANT (0.1ms) DISTRIBUTIONS ON 94 BINS ===")
for lbl, fn in [
    ("Flat94",              lambda i: A0),
    ("Flat94 * 2 (+6dB)",   lambda i: 2.0*A0),
    ("TwoLvl LoQuiet",      lambda i: 0.2*A0 if i < 47 else 1.4*A0),
    ("TwoLvl HiQuiet",      lambda i: 1.4*A0 if i < 47 else 0.2*A0),
    ("TwoLvl Alternating",  lambda i: 0.2*A0 if (i % 2 == 0) else 1.4*A0),
    ("Step 71x1+23x100",    lambda i: A0 if i < 71 else 10.0*A0),
    ("Step 69x1+25x100",    lambda i: A0 if i < 69 else 10.0*A0),
    ("Step 23x100+71x1",    lambda i: 10.0*A0 if i < 23 else A0),
    ("Step 93x1+1x1000",    lambda i: 31.6*A0 if i == 50 else A0),
    ("Exp94",               None),
]:
    if fn is None:
        r2 = random.Random(42)
        ws = [-math.log(r2.random()) for _ in range(94)]
        m = sum(ws)/94.0
        bins = {40+i: A0*math.sqrt(ws[i]/m) for i in range(94)}
    else:
        bins = {40+i: fn(i) for i in range(94)}
    v, r2 = oracle_vinst(make_sig(bins, pre_eq=True))
    print(f"  {lbl:20s}: v_inst = {v:7.2f} dB   (y2_rat={r2:.4f})")

print("\n=== 2. SWEEP P2+29 (Bandwidth), P2+5 (MaskBandMin), P2+6 (MaskBandMax) ===")
s_flat = make_sig({k: A0 for k in range(40, 134)}, pre_eq=True)
s_q1   = make_sig({k: A0 for k in range(40, 64)}, pre_eq=True)
s_q2   = make_sig({k: A0 for k in range(64, 88)}, pre_eq=True)
s_1t   = make_sig({80: 0.01}, pre_eq=False) # 6000 Hz single tone
for bw in [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]:
    vf, _ = oracle_vinst(s_flat, [("LSM", P2+29, bw)])
    vq1, _ = oracle_vinst(s_q1, [("LSM", P2+29, bw)])
    vq2, _ = oracle_vinst(s_q2, [("LSM", P2+29, bw)])
    v1, _ = oracle_vinst(s_1t, [("LSM", P2+29, bw)])
    print(f"  Bandwidth={bw:4.1f}: Flat94={vf:6.2f}, Q1={vq1:6.2f}, Q2={vq2:6.2f}, 1tone(6k)={v1:6.2f}")

print("\n=== 3. SWEEP MaskBandMin / MaskBandMax ON Flat94, Q1, Q2, 1tone(6k) ===")
for fmin, fmax in [(3000,10000), (3000,6000), (6000,10000), (4800,6600), (5000,7000)]:
    vf, _ = oracle_vinst(s_flat, [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    vq1, _ = oracle_vinst(s_q1, [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    vq2, _ = oracle_vinst(s_q2, [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    v1, _ = oracle_vinst(s_1t, [("LSM", P2+5, fmin), ("LSM", P2+6, fmax)])
    print(f"  [{fmin:5d}..{fmax:5d}]: Flat94={vf:6.2f}, Q1={vq1:6.2f}, Q2={vq2:6.2f}, 1tone(6k)={v1:6.2f}")

print("\n=== 4. SINGLE TONE SWEEP WITH INSTANT 0.1ms (amp=0.05 elec, pre_eq=False) ===")
for k in [24, 32, 40, 48, 56, 60, 64, 72, 80, 96, 112, 133, 160]:
    v, _ = oracle_vinst(make_sig({k: 0.05}, pre_eq=False))
    print(f"  1 bin k={k:3d} ({k*75:5d} Hz): v_inst = {v:7.2f} dB  (H_tw={20*math.log10(H_tw_mag[k]):6.1f})")
