import sys, math, array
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

def oracle_emask_trace(ch2_sig, instant=True, extra_ovs=()):
    N = len(ch2_sig); amp0 = 0.60 / hv600
    x0 = [amp0*math.sin(2*math.pi*600.0*i/SR) for i in range(N)]; z = [0.0]*N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",1048577,1.0),("LSM",P0+22,48.0),
           ("LSM",P2+9,100.0),("LSM",P2+10,100.0),("LSM",P2+11,100.0),
           ("LSM",P0+9,0.02),("LSM",P0+10,0.14),("LSM",P0+11,0.26),
           ("LSM",P0+12,-40.0),("LSM",P0+13,20.0),("LSM",P0+14,80.0),("LSM",P0+15,140.0)]
    if instant:
        ovs += [("LSM",P2+7,0.001),("LSM",P2+8,0.001),("LSM",P2+27,15.0),("LSM",P2+28,75.0)]
    ovs += list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    tr = []
    for b in range(N//256):
        i0, i1 = b*256 + 180, b*256 + 250
        den = sum(yu[k]**2 for k in range(i0,i1))
        if den < 1e-20: tr.append(-40.0); continue
        v_est = (math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/den)) * 0.60 / 0.99
        tr.append(-40.0 + (v_est - 0.02) / 0.002)
    return tr

N = 8192
ovs_pin = [("LSM", P2+5, 5950.0), ("LSM", P2+6, 6050.0)]
print("=== 1. DC / LOW-FREQ / HIGH-FREQ INTERACTION WITH 6k(0.005) IN [5950..6050] ===")
for lbl, fn in [
    ("6k(0.005) alone", lambda n: 0.005*math.cos(2*math.pi*6000*n/SR)),
    ("6k + DC(0.05)",   lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05),
    ("6k + 50Hz(0.05)", lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*50*n/SR)),
    ("6k + 300Hz(0.05)",lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*300*n/SR)),
    ("6k + 600Hz(0.05)",lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*600*n/SR)),
    ("6k + 1200Hz(0.05)",lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*1200*n/SR)),
    ("6k + 18kHz(0.05)",lambda n: 0.005*math.cos(2*math.pi*6000*n/SR) + 0.05*math.cos(2*math.pi*18000*n/SR)),
]:
    tr = oracle_emask_trace([fn(n) for n in range(N)], instant=True, extra_ovs=ovs_pin)
    print(f"  {lbl:20s}: v_inst = {sum(tr[-8:])/8.0:7.2f} dB")

print("\n=== 2. REAL CAPTURE ch2 -> ORACLE EXACT E_mask(t) (BOTH INSTANT & STOCK) ===")
for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    # Take first 400 blocks (102400 samples = 2.13s)
    ch2 = list(chs[2][:102400])
    tr_inst = oracle_emask_trace(ch2, instant=True)
    tr_stck = oracle_emask_trace(ch2, instant=False)
    print(f"\n  {cap} (400 blocks):")
    print(f"    instant: min={min(tr_inst[5:]):.1f}, med={sorted(tr_inst[5:])[len(tr_inst[5:])//2]:.1f}, max={max(tr_inst[5:]):.1f}, >22dB: {sum(v>22 for v in tr_inst[5:])}/395")
    print(f"    stock  : min={min(tr_stck[5:]):.1f}, med={sorted(tr_stck[5:])[len(tr_stck[5:])//2]:.1f}, max={max(tr_stck[5:]):.1f}, >22dB: {sum(v>22 for v in tr_stck[5:])}/395")
    # Print top 10 loudest blocks of instant E_mask!
    top = sorted(range(5, len(tr_inst)), key=lambda b: -tr_inst[b])[:8]
    print("    top blocks (b: inst / stock):", [(b, round(tr_inst[b],1), round(tr_stck[b],1)) for b in top])
    # Also print a slice where stock is active
    act = [b for b in range(5, len(tr_stck)) if tr_stck[b] > 20.0]
    if act:
        print(f"    first 10 active stock blocks (>20dB): {[(b, round(tr_inst[b],1), round(tr_stck[b],1)) for b in act[:10]]}")
