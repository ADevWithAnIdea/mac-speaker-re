import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]; cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_resp[i] for i in range(1024)]; tg = cfg2.tweeter_gain

print("=== MASKING PARAMS IN LSM ===")
for pid, info in sorted(ps.items()):
    nm = info["name"]
    if any(w in nm.lower() for w in ["mask", "tweet", "band", "freq", "thresh", "gain"]):
        if pid >= 1048576 or (P0 <= pid < P0+1024) or (P2 <= pid < P2+1024):
            print(f"  {pid:8d} ({pid-P0 if P0<=pid<P0+1024 else (pid-P2 if P2<=pid<P2+1024 else pid):+6d}): {nm:40s} = {info['val']}")

rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0/z
    return abs((bv0 - bv0*zm1*zm1)/(1.0 + a1_c*zm1 + a2_c*zm1*zm1)) * cfg0.volts_full_scale
hv600 = hv_steady(600.0)

def oracle_vinst(ch2_sig):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    # Instant MaskAttack=0.1ms, MaskAttackFast=0.1ms, MaskRelease=0.1ms!
    # Map E_mask in [-40, +140] dB linearly to v_lim in [0.02, 0.38] (slope 0.002 / dB)
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+7,0.1),("LSM",P2+8,0.1),("LSM",P2+27,0.1),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)]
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

print("\n=== 1. TRUE INSTANT v_inst FOR SINGLE TONES (amp=0.05 elec, pre_eq=False) ===")
for k in [8, 16, 24, 32, 40, 48, 56, 60, 64, 72, 80, 96, 112, 133, 160, 200]:
    v = oracle_vinst(make_sig({k: 0.05}, pre_eq=False))
    print(f"  1 bin k={k:3d} ({k*75:5d} Hz): v_inst = {v:7.2f} dB  (H_tw={20*math.log10(H_tw_mag[k]):6.1f}, v - H_tw = {v - 20*math.log10(H_tw_mag[k]):6.2f})")

print("\n=== 2. TRUE INSTANT v_inst FOR DISTRIBUTIONS ON 94 BINS (k=40..133, pre_eq=True) ===")
for lbl, fn in [
    ("Flat94",              lambda i: A0),
    ("TwoLvl LoQuiet",      lambda i: 0.2*A0 if i < 47 else 1.4*A0),
    ("TwoLvl HiQuiet",      lambda i: 1.4*A0 if i < 47 else 0.2*A0),
    ("TwoLvl Alternating",  lambda i: 0.2*A0 if (i % 2 == 0) else 1.4*A0),
    ("TwoLvl 4-bin",        lambda i: 0.2*A0 if ((i//4) % 2 == 0) else 1.4*A0),
    ("TwoLvl 8-bin",        lambda i: 0.2*A0 if ((i//8) % 2 == 0) else 1.4*A0),
    ("Step 71x1+23x100",    lambda i: A0 if i < 71 else 10.0*A0),
    ("Step 69x1+25x100",    lambda i: A0 if i < 69 else 10.0*A0),
    ("Step 23x100+71x1",    lambda i: 10.0*A0 if i < 23 else A0),
    ("Exp94",               None),
]:
    if fn is None:
        r2 = random.Random(42)
        ws = [-math.log(r2.random()) for _ in range(94)]
        m = sum(ws)/94.0
        bins = {40+i: A0*math.sqrt(ws[i]/m) for i in range(94)}
    else:
        bins = {40+i: fn(i) for i in range(94)}
    v = oracle_vinst(make_sig(bins, pre_eq=True))
    print(f"  {lbl:20s}: v_inst = {v:7.2f} dB")

print("\n=== 3. TRUE INSTANT v_inst FOR Q1/Q2/Q3/Q4 & M-bin CONTIGUOUS (pre_eq=True, A0) ===")
for lbl, r in [
    ("Q1 (40..63)", range(40,64)), ("Q2 (64..87)", range(64,88)),
    ("Q3 (88..111)", range(88,112)), ("Q4 (112..133)", range(112,134)),
    ("Q1+Q2", range(40,88)), ("Q2+Q3", range(64,112)), ("Q3+Q4", range(88,134)),
    ("Q1+Q4", list(range(40,64))+list(range(112,134))),
    ("Q2+Q3+Q4", range(64,134)),
    ("k=40..55 (16)", range(40,56)), ("k=48..63 (16)", range(48,64)),
    ("k=56..71 (16)", range(56,72)), ("k=64..79 (16)", range(64,80)),
    ("k=40..60 (21)", range(40,61)), ("k=40..61 (22)", range(40,62)),
    ("k=40..62 (23)", range(40,63)), ("k=40..63 (24)", range(40,64)),
    ("Spaced /4 (24)", range(40,134,4)), ("Spaced /8 (12)", range(40,134,8)),
    ("k=10..39 (<3k)", range(10,40)), ("k=134..200 (>10k)", range(134,200)),
]:
    v = oracle_vinst(make_sig({k: A0 for k in r}, pre_eq=True))
    print(f"  {lbl:20s}: v_inst = {v:7.2f} dB")
