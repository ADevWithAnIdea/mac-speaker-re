import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]; cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_resp[i] for i in range(1024)]; tg = cfg2.tweeter_gain
hann = [0.5*(1 - math.cos(2*math.pi*i/640.0)) for i in range(640)]
wnorm = sum(w*w for w in hann)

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

# Compute exact TweeterResponse magnitude |H_tw(k)| at each 640-pt bin k=40..133!
H_tw_mag = {}
for k in range(40, 134):
    re = sum(ir[n]*math.cos(2*math.pi*k*n/640.0) for n in range(1024))
    im = sum(ir[n]*math.sin(2*math.pi*k*n/640.0) for n in range(1024))
    H_tw_mag[k] = math.hypot(re, im) * tg

# Build PERIODIC 640-sample signals (ZERO hop-to-hop variance!) pre-equalized by 1/|H_tw(k)|
# so the acoustic pressure in EVERY bin k=40..133 has EXACT controlled power P_k!!
N = 20480
rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(40, 134)}

def make_periodic_bins(bin_amps):
    # bin_amps: dict k -> acoustic amplitude in Pascals (divided by H_tw_mag[k] for electrical input!)
    frame = [0.0] * 640
    for k, amp_pa in bin_amps.items():
        if amp_pa <= 0.0: continue
        a_elec = amp_pa / H_tw_mag[k]
        p = ph[k]
        for n in range(640):
            frame[n] += a_elec * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

# Reference acoustic amplitude: 1e-2 Pa per bin -> 94 bins => total p_rms^2 = 94 * 0.5 * 1e-4 = 4.7e-3 Pa^2
# SPL_total = 10*log10(4.7e-3 / 4e-10) = 70.70 dB SPL!
A0 = 1e-2 / math.sqrt(94.0) # total acoustic SPL = 10*log10(0.5*1e-4 / 4e-10) = 50.97 dB SPL!

print("=== EXP 1: Pre-equalized PERIODIC 640-sample signals (EXACT controlled bin powers P_k, ZERO variance!) ===")
# 1a. Fill M bins out of 94 with EQUAL acoustic amplitude A0 (k = 40..40+M-1)
#Wait: space M bins evenly across 40..133 so Hann leakage doesn't overlap adjacent empty bins?
# First test contiguous vs spaced!
for M in (22, 23, 24, 25, 30, 47, 70, 94):
    bins = {40 + i: A0 for i in range(M)}
    oe = oracle_emask(make_periodic_bins(bins))
    # Also compute exact analytical predictions (assuming total 94 bins = 50.97 dB SPL):
    # bot75_sum of M equal bins: max(M - 23, 0) / 94 of 50.97 dB!
    print(f"  Contiguous M={M:2d}/94 equal bins: Oracle E_mask = {oe:6.2f} dB")

print("\n=== EXP 2: Same total power, DIFFERENT distributions across all 94 bins! ===")
# (A) Flat94: all 94 bins = A0 (P_k = 1)
# (B) Step70_24: 70 bins = A0, top 24 bins = 10*A0 (top 25% are 100x louder! Tests if top 25% are IGNORED or WINSORIZED!)
# (C) Step70_23: 71 bins = A0, top 23 bins = 10*A0 (23/94 = 24.5% loud!)
# (D) Step70_25: 69 bins = A0, top 25 bins = 10*A0 (25/94 = 26.6% loud!)
# (E) Exp94: 94 bins with P_k ~ Exp(1), normalized to same mean P_k = 1
# (F) TwoLevel: 47 bins = 0.2*A0, 47 bins = 1.4*A0 (mean P = 1.0)
# (G) Linear94: P_k = (i+1)/47.5 for i=0..93 (mean P = 1.0)
rng_e = random.Random(99)
exp_p = [-math.log(rng_e.random()) for _ in range(94)]
m_exp = sum(exp_p) / 94.0
exp_p = [p / m_exp for p in exp_p]

tests = [
    ("Flat94 (all=1)",          {40+i: A0 for i in range(94)}),
    ("Step: 71x1 + 23x100",     {40+i: (10*A0 if i >= 71 else A0) for i in range(94)}),
    ("Step: 70x1 + 24x100",     {40+i: (10*A0 if i >= 70 else A0) for i in range(94)}),
    ("Step: 69x1 + 25x100",     {40+i: (10*A0 if i >= 69 else A0) for i in range(94)}),
    ("Step: 70x1 + 24x10000",   {40+i: (100*A0 if i >= 70 else A0) for i in range(94)}),
    ("Exp94 (mean P=1)",        {40+i: A0*math.sqrt(exp_p[i]) for i in range(94)}),
    ("TwoLevel (47x.04,47x1.96)",{40+i: (0.2*A0 if i < 47 else 1.4*A0) for i in range(94)}),
    ("Linear94 (P=1..94)",      {40+i: A0*math.sqrt((i+1)/47.5) for i in range(94)}),
]
for lbl, bins in tests:
    oe = oracle_emask(make_periodic_bins(bins))
    ps_k = sorted([(a/A0)**2 for a in bins.values()])
    # Compare against candidate estimators (relative to Flat94 = 0 dB):
    b75 = 10*math.log10(sum(ps_k[:71]) / 71.0)
    b74 = 10*math.log10(sum(ps_k[:70]) / 70.0)
    g75 = 10*math.log10(math.exp(sum(math.log(max(p,1e-12)) for p in ps_k[:71])/71.0))
    amp75 = 20*math.log10(sum(math.sqrt(p) for p in ps_k[:71]) / 71.0)
    p75 = 10*math.log10(ps_k[70])
    med = 10*math.log10(ps_k[47])
    print(f"  {lbl:28s}: O={oe:6.2f} (dFlat={oe-0:6.2f}) | b75={b75:+6.2f} b74={b74:+6.2f} g75={g75:+6.2f} amp75={amp75:+6.2f} p75={p75:+6.2f} med={med:+6.2f}")

# =====================================================================
# EXP 3: Test if TweeterResponse is applied in TIME domain or FREQ domain,
# and test Hann vs Rectangular window by shifting ONE tone by +0.5 bin (37.5 Hz)!
# =====================================================================
print("\n=== EXP 3: Non-periodic Flat94 (random-freq / +0.5 bin) vs Periodic Flat94 ===")
# Shift all 94 tones by +0.5 bin (k + 0.5 -> half-bin offset, maximum Hann/rect scalloping!)
frame_half = [0.0] * N
for k in range(40, 134):
    a_elec = A0 / H_tw_mag[k]
    p = ph[k]
    w = 2*math.pi*(k + 0.5)/640.0
    for n in range(N):
        frame_half[n] += a_elec * math.cos(w * n + p)
oe_half = oracle_emask(frame_half)
oe_int  = oracle_emask(make_periodic_bins({40+i: A0 for i in range(94)}))
print(f"  Integer bins (k):    Oracle E_mask = {oe_int:.2f} dB")
print(f"  Half-bin (k + 0.5):  Oracle E_mask = {oe_half:.2f} dB (diff = {oe_half - oe_int:+.2f} dB)")
