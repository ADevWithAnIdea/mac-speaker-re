import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034 * 1024; P2 = 1036 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg0 = st0.cfg_c.ch[0]
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * cfg0.volts_full_scale
hv600 = hv_steady(600.0)

rng2 = random.Random(42)
phases = [rng2.uniform(0, 2*math.pi) for _ in range(320)]
unit_noise = [0.0] * 640
for n in range(640):
    s = sum(math.cos(2.0 * math.pi * k * n / 640.0 + phases[k]) for k in range(36, 140))
    unit_noise[n] = s / math.sqrt(104.0 * 0.5)

def measure_emask_trace(ch2_sig, extra_ovs=None):
    N = len(ch2_sig); n_blks = N // 256
    amp0 = 0.60 / hv600
    x0 = [amp0 * math.sin(2*math.pi*600.0*i/SR) for i in range(N)]
    z = [0.0] * N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs_off = [("LSM", 1048587, 0.0)]
    ovs_on = [
        ("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
        ("LSM", 1048577, 1.0), ("LSM", P0 + 22, 48.0),
        ("LSM", P0 + 9, 0.02), ("LSM", P0 + 10, 0.22), ("LSM", P0 + 11, 0.42),
        ("LSM", P0 + 12, 0.0), ("LSM", P0 + 13, 40.0), ("LSM", P0 + 14, 80.0), ("LSM", P0 + 15, 120.0),
    ]
    if extra_ovs: ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]
    es = []
    for blk in range(n_blks):
        i0 = blk * 256 + 180; i1 = blk * 256 + 250
        if i1 > N: break
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0, i1)))
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0, i1)))
        v_est = (ro / max(ru, 1e-12)) * 0.60 / 0.99
        es.append((v_est - 0.02) / 0.005)
    return es

# 1. Check EXACT step-down release with deterministic flat noise (-30 dBFS -> -30-drop) over 300 blocks!
print("=== 1. Deterministic step-down release (-30 dBFS -> -30-drop, MaskRelease=150ms) ===")
N_rel = 260 * 256
for drop in (5, 10, 15, 20, 30, 40):
    sig = [(10.0**(-30/20.0) if i < 60*256 else 10.0**((-30-drop)/20.0)) * unit_noise[i % 640] for i in range(N_rel)]
    es = measure_emask_trace(sig, [("LSM", P2+8, 0.150)])
    print(f"  drop={drop:2d}dB (steady_pre={es[58]:5.1f}): b61={es[61]:5.1f} b70={es[70]:5.1f} b90={es[90]:5.1f} b140={es[140]:5.1f} b250={es[250]:5.1f} (exp_low={61.7-drop:5.1f})")

# 2. Check EXACT hop-by-hop attack on clean 1-hop step (NO half-overlap: align step at 300*256 = 76800 = 120*640!)
# Print EVERY SINGLE BLOCK b=298..316 so we see exact hop times and values!
print("\n=== 2. Exact block-by-block b=298..316 on -50 -> -30 (MA=75/150/300, MAF=15, MAR=75) ===")
N_l = 340 * 256
sig20 = [(10.0**(-50/20.0) if i < 300*256 else 10.0**(-30/20.0)) * unit_noise[i % 640] for i in range(N_l)]
for ma_ms in (75.0, 150.0, 300.0):
    es = measure_emask_trace(sig20, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, 15.0), ("LSM", P2+28, 75.0)])
    print(f"  MA={ma_ms:5.1f}ms b299..315:", [round(es[b], 2) for b in range(299, 316)])

# 3. Check WHAT happens in p221 with MA=1000ms after 8 SECONDS settle (step_blk=1500? too long — test with MaskAttack=1000ms on -30 -> -20 vs step_blk=100 vs 400!)
print("\n=== 3. Check MA=300ms vs 1000ms at step_blk=60 vs 300 vs 600 (prove hidden e_slow!) ===")
for sb in (60, 250, 500):
    N_t = (sb + 30) * 256
    sig = [(10.0**(-50/20.0) if i < sb*256 else 10.0**(-30/20.0)) * unit_noise[i % 640] for i in range(N_t)]
    row = []
    for ma_ms in (75.0, 300.0, 1000.0):
        es = measure_emask_trace(sig, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, 15.0), ("LSM", P2+28, 75.0)])
        row.append(f"MA={int(ma_ms)}: e0={es[sb-2]:.1f} h2={es[sb+4]:.1f} h3={es[sb+6]:.1f}")
    print(f"  settle={sb*256/SR:.2f}s | " + " | ".join(row))
