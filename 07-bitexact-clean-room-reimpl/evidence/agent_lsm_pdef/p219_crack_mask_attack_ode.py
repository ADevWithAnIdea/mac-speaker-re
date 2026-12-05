import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
P2 = 1036 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg0 = st0.cfg_c.ch[0]
cfg2 = st0.cfg_c.ch[2]

print("ch2 mask params:")
for off in (5, 6, 7, 8, 27, 28):
    p = params[P2 + off]
    print(f"  P2+{off:2d} ({P2+off}): {p['name']} = {p['val']}")
print("ch0 mask curve:",
      "ME=", [round(cfg0.mask_energy[i], 2) for i in range(4)],
      "VL=", [round(cfg0.velocity_limit[i], 5) for i in range(3)])

# Helper: invert masked VelocityLimit(E_mask) using ch0 600 Hz probe!
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * cfg0.volts_full_scale

hv600 = hv_steady(600.0)

# To map E_mask linearly across [0..100 dB] without saturation, set:
#   ME = [0, 40, 80, 120], VL = [0.02, 0.22, 0.42] -> slope = 0.005 m/s per dB!
#   Then for ch0 600 Hz with v_in = 0.60 m/s (MaxAtt=36 dB, FastRel=5ms so g tracks INSTANTLY!):
#   v_lim_eff ≈ g * v_in / 0.99 -> E_mask = (v_lim_eff - 0.02) / 0.005!
def measure_emask_trace(ch2_sig, extra_ovs=None, n_blks=None):
    N = len(ch2_sig)
    if n_blks is None: n_blks = N // 256
    # ch0 = steady 600 Hz with v_in = 0.60 m/s
    amp0 = 0.60 / hv600
    x0 = [amp0 * math.sin(2*math.pi*600.0*i/SR) for i in range(N)]
    z = [0.0] * N
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", ch2_sig), array.array("f", z)])
    ovs_off = [("LSM", 1048587, 0.0)]
    ovs_on = [
        ("LSM", 1048587, 0.0),  # CR=0
        ("LSM", 1048580, 0.0),  # Peak=0
        ("LSM", 1048581, 0.0),  # Disp=0
        ("LSM", 1048582, 1.0),  # Vel=1
        ("LSM", 1048584, 0.0),  # Temp=0
        ("LSM", 1048577, 1.0),  # FastReleaseTime = 1 ms (instant release!)
        ("LSM", P0 + 22, 48.0), # MaxAtt = 48 dB (no clamp!)
        ("LSM", P0 + 9,  0.02), # VL0
        ("LSM", P0 + 10, 0.22), # VL1
        ("LSM", P0 + 11, 0.42), # VL2
        ("LSM", P0 + 12, 0.0),  # ME0
        ("LSM", P0 + 13, 40.0), # ME1
        ("LSM", P0 + 14, 80.0), # ME2
        ("LSM", P0 + 15, 120.0),# ME3
    ]
    if extra_ovs: ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]
    # Note: 352-sample latency -> output at blk*256 + 160..256 holds steady gain for chunk (blk - 1)!
    # Actually at blk*256 + 192..256 (after 160-samp attack ramp), g is flat!
    es = []
    for blk in range(n_blks):
        i0 = blk * 256 + 180; i1 = blk * 256 + 250
        if i1 > N: break
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0, i1)))
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0, i1)))
        g = ro / max(ru, 1e-12)
        # g_steady ≈ 0.99 * v_lim / 0.60 (with soft-knee ~0.99)
        v_est = g * 0.60 / 0.99
        e_est = (v_est - 0.02) / 0.005
        es.append(e_est)
    return es

# =====================================================================
# 1. Inspect VelOnly + ch2 WN@-42dBFS (exact probe11 test!) block-by-block!
# =====================================================================
print("\n=== 1. Exact probe11 'VelOnly + ch2 WN@-42dBFS': Oracle vs Ours blk=0..35 ===")
rng = random.Random(7)
N_m = 24000
wn_amp = 10.0 ** (-42.0 / 20.0)
xvm = array.array("f", [0.0] * (N_m * 4))
for i in range(N_m):
    xvm[i * 4 + 0] = 0.25 * math.sin(2.0 * math.pi * 521.0 * i / SR)
    xvm[i * 4 + 2] = wn_amp * rng.gauss(0.0, 1.0)
ov_v0 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
         ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
yo_m = oracle.deinterleave(oracle.run_box("LSM", xvm, in_ch=4, block_size=512, protection="default", overrides=ov_v0), 4)[0]
st_m = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v0)
ym_m = oracle.deinterleave(st_m.process_interleaved(xvm, in_ch=4, block_size=512), 4)[0]
yu_m = oracle.deinterleave(oracle.run_box("LSM", xvm, in_ch=4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[0]
for b in list(range(0, 22)) + [30, 45, 60, 80]:
    i0, i1 = b*256, (b+1)*256
    ru = math.sqrt(sum(yu_m[k]**2 for k in range(i0, i1))/256)
    ro = math.sqrt(sum(yo_m[k]**2 for k in range(i0, i1))/256)
    rm = math.sqrt(sum(ym_m[k]**2 for k in range(i0, i1))/256)
    print(f"  blk={b:2d}: g_oracle={ro/max(ru,1e-9):.4f}  g_ours={rm/max(ru,1e-9):.4f}  diff={rm/max(ru,1e-9)-ro/max(ru,1e-9):+.4f}")

# =====================================================================
# 2. Clean step-up attack sweep!
# Use periodic 640-sample deterministic broadband noise (flat spectrum in 3-10kHz!)
# so v_inst is 100% CONSTANT (zero random block-to-block variance!)
# =====================================================================
print("\n=== 2. Clean deterministic broadband noise step-up: measure EXACT E_mask(blk)! ===")
# Build a 640-sample periodic multi-sine with ALL 94 bins in 3000..10000 Hz (random fixed phases)
# so every 640-sample Hann DFT has IDENTICAL spectrum at every chunk!
rng2 = random.Random(42)
phases = [rng2.uniform(0, 2*math.pi) for _ in range(320)]
unit_noise = [0.0] * 640
for n in range(640):
    s = 0.0
    for k in range(36, 140): # 2700 .. 10500 Hz
        s += math.cos(2.0 * math.pi * k * n / 640.0 + phases[k])
    unit_noise[n] = s / math.sqrt(104.0 * 0.5)

# First check steady-state E_mask at -40, -50, -60, -70, -80 dBFS and silence!
N_step = 80 * 256
def make_step_sig(db_pre, db_post, step_blk=40):
    a_pre = 0.0 if db_pre is None else 10.0**(db_pre / 20.0)
    a_post = 0.0 if db_post is None else 10.0**(db_post / 20.0)
    sig = [0.0] * N_step
    for i in range(N_step):
        a = a_pre if i < step_blk * 256 else a_post
        sig[i] = a * unit_noise[i % 640]
    return sig

# Sweep step size delta_dB landing at db_post = -30 dBFS (well inside [0..80 dB SPL] linear window!)
print("\n--- Step to -30 dBFS from various db_pre (stock ch2: Att=75ms, AttFast=15ms, Range=75dB) ---")
for db_pre in (None, -90, -70, -50, -40, -35):
    es = measure_emask_trace(make_step_sig(db_pre, -30, step_blk=30))
    # Print steady pre, and blks 29..42, plus steady post (blk 75)
    e_pre = es[28]; e_post = es[75]
    seq = " ".join(f"{es[b]:5.1f}" for b in range(30, 42))
    print(f"  pre={str(db_pre):>4s} -> -30 (E: {e_pre:5.1f} -> {e_post:5.1f}) | b30..41: {seq}")

# Sweep MaskAttack, MaskAttackFast, MaskAttackRange at fixed step -50 -> -30 (delta=20dB) and -90 -> -30 (delta=60dB)!
print("\n--- Parameter sweep: MaskAttack, MaskAttackFast, MaskAttackRange ---")
for db_pre, label_step in [(-50, "d=20dB"), (-90, "d=60dB"), (None, "sil->-30")]:
    sig = make_step_sig(db_pre, -30, step_blk=30)
    print(f"\n  [Step {label_step}]")
    for (ma, maf, mar) in [
        (0.075, 15.0, 75.0),
        (0.030, 15.0, 75.0),
        (0.150, 15.0, 75.0),
        (0.300, 15.0, 75.0),
        (0.075,  5.0, 75.0),
        (0.075, 30.0, 75.0),
        (0.075, 75.0, 75.0),
        (0.075, 15.0, 20.0),
        (0.075, 15.0, 40.0),
        (0.075, 15.0, 150.0),
    ]:
        ovs = [("LSM", P2 + 7, ma), ("LSM", P2 + 27, maf), ("LSM", P2 + 28, mar)]
        es = measure_emask_trace(sig, extra_ovs=ovs)
        seq = " ".join(f"{es[b]:5.1f}" for b in range(31, 41))
        print(f"    MA={ma*1e3:5.1f}ms MAF={maf:4.1f}ms MAR={mar:5.1f}dB | b31..40: {seq} | end={es[75]:5.1f}")
