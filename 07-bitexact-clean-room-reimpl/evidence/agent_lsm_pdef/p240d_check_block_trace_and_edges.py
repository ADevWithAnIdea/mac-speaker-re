import sys, math, array, random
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

def run_trace(ch2_sig, extra_ovs=(), N=32768):
    ch2_sig = ch2_sig[:N]
    amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    # Use stock MaskAttack=0.001, MaskRelease=0.001, MaskAttackFast=15 (fast!), MaskAttackRange=1!
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P2+7,0.001),("LSM",P2+8,0.001),("LSM",P2+27,15.0),("LSM",P2+28,75.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    tr = []
    for b in range(N//256):
        i0, i1 = b*256 + 180, b*256 + 250
        den = sum(yu[k]**2 for k in range(i0,i1))
        if den < 1e-20:
            tr.append(-40.0); continue
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/den)) * 0.60 / 0.99
        tr.append(-40.0 + (v_est - 0.02) / 0.002)
    return tr

rng = random.Random(123)
ph = {k: rng.uniform(0, 2*math.pi) for k in range(1, 320)}
def make_sig(bin_amps, N=32768):
    frame = [0.0] * 640
    for k, a in bin_amps.items():
        p = ph[k]
        for n in range(640):
            frame[n] += a * math.cos(2*math.pi*k*n/640.0 + p)
    return [frame[i % 640] for i in range(N)]

ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]

print("=== 1. CHECK CONVERGENCE OVER 128 BLOCKS (0.68s) FOR 6k ALONE vs 6k+1.2k vs M=1 vs Flat94 ===")
for lbl, bins in [
    ("6k(0.005) alone", {80: 0.005}),
    ("6k(0.005)+1.2k(0.05)", {80: 0.005, 16: 0.05}),
    ("6k(0.005)+2.4k(0.05)", {80: 0.005, 32: 0.05}),
    ("M=1 (79..81, 0.005)", {79:0.005, 80:0.005, 81:0.005}),
    ("Flat94 (0.005)", {k: 0.005 for k in range(40, 134)}),
]:
    tr = run_trace(make_sig(bins), ovs_pin)
    print(f"  {lbl:22s}: b10={tr[10]:6.2f}, b25={tr[25]:6.2f}, b50={tr[50]:6.2f}, b100={tr[100]:6.2f}, b125={tr[125]:6.2f}")

print("\n=== 2. MAP ALL STEP EDGES OF MaskBandMax (MaskBandMin=3000, sig=Flat94 0.005) FROM 3000..10000 ===")
s_flat = make_sig({k: 0.005 for k in range(40, 134)}, N=8192)
prev = None
edges = []
for fmax in range(3000, 10001, 50):
    tr = run_trace(s_flat, [("LSM", P2+5, 3000.0), ("LSM", P2+6, float(fmax))], N=8192)
    v = sum(tr[-8:])/8.0
    if prev is not None and abs(v - prev) > 0.05:
        edges.append((fmax-50, fmax, round(prev, 2), round(v, 2)))
    prev = v
print(f"  Found {len(edges)} edges in [3000..10000]:")
for e in edges:
    print(f"    {e[0]:5d} -> {e[1]:5d} Hz: {e[2]:6.2f} -> {e[3]:6.2f} dB")

print("\n=== 3. ALSO CHECK 6k(0.005) + 1.2k(0.05) WITH TWO DIFFERENT PHASES OF 1.2k AND NON-HARMONIC 1234 Hz! ===")
N = 16384
s_base = [0.005*math.cos(2*math.pi*6000*n/SR) for n in range(N)]
for lbl, f2, ph2 in [("1200Hz ph=0", 1200.0, 0.0), ("1200Hz ph=1.2", 1200.0, 1.2),
                     ("1234Hz ph=0", 1234.0, 0.0), ("1500Hz ph=0", 1500.0, 0.0), ("9000Hz ph=0", 9000.0, 0.0)]:
    s = [s_base[n] + 0.05*math.cos(2*math.pi*f2*n/SR + ph2) for n in range(N)]
    tr = run_trace(s, ovs_pin, N=N)
    print(f"  6k(0.005) + {lbl:16s}: b30={tr[30]:6.2f}, b60={tr[60]:6.2f}")
