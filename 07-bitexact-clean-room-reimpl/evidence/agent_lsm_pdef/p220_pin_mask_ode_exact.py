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

# =====================================================================
# 1. Exact hop-by-hop alpha on step -50 -> -30 (d=20dB) & -70 -> -30 (d=40dB)
# Sweep MA = 15, 25, 40, 60, 75, 100, 150, 200, 300, 600, 1000 ms (with MAF=15ms, MAR=75dB)
# AND also sweep MA with MAF = MA (to see pure single-rate MA without adaptive term!)
# =====================================================================
N_s = 70 * 256
def make_step(db_pre, db_post, step_blk=30):
    a0 = 0.0 if db_pre is None else 10.0**(db_pre/20.0)
    a1 = 10.0**(db_post/20.0)
    return [(a0 if i < step_blk*256 else a1) * unit_noise[i % 640] for i in range(N_s)]

print("=== 1A. Pure single-rate check: MAF = MA (no adaptive speedup!) on d=20dB (-50 -> -30) ===")
sig20 = make_step(-50, -30, 30)
for ma_ms in (15.0, 30.0, 75.0, 150.0, 300.0):
    es = measure_emask_trace(sig20, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, ma_ms), ("LSM", P2+28, 75.0)])
    # Hops after b30 land at b31 (hop1), b34 (hop2), b36 (hop3), b39 (hop4), b41 (hop5)
    e0 = es[28]; einf = 61.7
    hops = [es[b] for b in (31, 34, 36, 39, 41)]
    r1 = (einf - hops[0]) / (einf - e0)
    r2 = (einf - hops[1]) / (einf - hops[0])
    r3 = (einf - hops[2]) / (einf - hops[1])
    tau2 = -13.3333 / math.log(max(min(r2, 0.9999), 1e-6))
    print(f"  MA=MAF={ma_ms:5.1f}ms | hops={[round(h,1) for h in hops]} | r1={r1:.4f} r2={r2:.4f} r3={r3:.4f} -> tau_hop2={tau2:6.2f}ms")

print("\n=== 1B. Sweep MA = 15..1000ms (FIXED MAF=15ms, MAR=75dB) on d=20dB (-50 -> -30) ===")
for ma_ms in (15.0, 25.0, 40.0, 60.0, 75.0, 100.0, 150.0, 200.0, 300.0, 600.0, 1000.0):
    es = measure_emask_trace(sig20, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, 15.0), ("LSM", P2+28, 75.0)])
    e0 = es[28]; einf = 61.7
    hops = [es[b] for b in (31, 34, 36, 39, 41)]
    r1 = (einf - hops[0]) / (einf - e0)
    r2 = (einf - hops[1]) / (einf - hops[0])
    tau1 = -13.3333 / math.log(max(min(r1, 0.9999), 1e-6))
    tau2 = -13.3333 / math.log(max(min(r2, 0.9999), 1e-6))
    print(f"  MA={ma_ms:6.1f}ms (MAF=15,MAR=75) | hops={[round(h,1) for h in hops]} | r1={r1:.4f}(tau={tau1:5.1f}ms) r2={r2:.4f}(tau={tau2:5.1f}ms)")

print("\n=== 1C. Sweep delta_dB = 5, 10, 20, 40, 60, 80 dB with stock (MA=75ms, MAF=15ms, MAR=75dB) ===")
for db_pre in (-35, -40, -50, -70, -90, -110):
    sig = make_step(db_pre, -30, 30)
    es = measure_emask_trace(sig)
    e0 = es[28]; einf = 61.7
    hops = [es[b] for b in (31, 34, 36, 39, 41)]
    r1 = (einf - hops[0]) / (einf - e0)
    r2 = (einf - hops[1]) / (einf - hops[0])
    tau1 = -13.3333 / math.log(max(min(r1, 0.9999), 1e-6))
    tau2 = -13.3333 / math.log(max(min(r2, 0.9999), 1e-6))
    print(f"  d={-30-db_pre:3d}dB (e0={e0:5.1f}) | hops={[round(h,1) for h in hops]} | r1={r1:.4f}(tau={tau1:5.1f}ms) r2={r2:.4f}(tau={tau2:5.1f}ms)")

# =====================================================================
# 2. Check t=0 initial state: turn on -30 dBFS at blk=0 vs after 30 blocks of silence!
# =====================================================================
print("\n=== 2. Initial state at t=0: -30 dBFS starting at blk=0 vs after 30 blocks of silence ===")
sig_t0 = [10.0**(-30/20.0) * unit_noise[i % 640] for i in range(30 * 256)]
es_t0 = measure_emask_trace(sig_t0)
print("  t=0 start (-30dBFS) b0..15:", [round(x, 1) for x in es_t0[:16]])
sig_sil = make_step(None, -30, 30)
es_sil = measure_emask_trace(sig_sil)
print("  after 30blks sil   b30..45:", [round(x, 1) for x in es_sil[30:46]])
# Also check with MAF = 75ms (slow!) at t=0 to read exact E_init!
es_t0_slow = measure_emask_trace(sig_t0, [("LSM", P2+7, 0.075), ("LSM", P2+27, 75.0)])
print("  t=0 start (MA=MAF=75ms) b0..15:", [round(x, 1) for x in es_t0_slow[:16]])

# =====================================================================
# 3. Inspect system_sounds_v100_Pdef blk=50..70 (why got_rms/ref_rms = 1.54 at blk=61..65?)
# =====================================================================
print("\n=== 3. system_sounds_v100_Pdef blk=52..68: Oracle vs Ours vs ch2=0 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef"
inp = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
ref = oracle.read_f32(cap_dir / "10_LSM.f32")
ic = oracle.deinterleave(inp, 4)
# Zero out ch2/ch3 to see how much masking Oracle actually has at blk=55..68!
z_ch = array.array("f", [0.0]*len(ic[0]))
inp_z = oracle.interleave([ic[0], ic[1], z_ch, z_ch])
ref_z = oracle.deinterleave(oracle.run_box("LSM", inp_z, in_ch=4, block_size=512, protection="default", pilot="off"), 4)[0]
st = Stage10bLSMPdef.from_lsm_params(params)
got = oracle.deinterleave(st.process_interleaved(inp, in_ch=4, block_size=512), 4)[0]
rc0 = oracle.deinterleave(ref, 4)[0]
for b in range(52, 68):
    i0, i1 = b*256, (b+1)*256
    rr = math.sqrt(sum(rc0[k]**2 for k in range(i0,i1))/256)
    rz = math.sqrt(sum(ref_z[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(got[k]**2 for k in range(i0,i1))/256)
    c2 = math.sqrt(sum(ic[2][k]**2 for k in range(i0,i1))/256)
    print(f"  blk={b:2d}: ref={rr:.4f}  ref(ch2=0)={rz:.4f}  ours={rg:.4f}  ch2_rms={c2:.4f}")
