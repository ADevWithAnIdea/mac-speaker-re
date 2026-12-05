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
# 1. LONG SETTLE (step_blk = 300 = 1.6s!) -> test MA = 15..1000ms (FIXED MAF=15ms, MAR=75dB)
# =====================================================================
print("=== 1. LONG SETTLE (step_blk=300, 1.6s!) d=20dB (-50 -> -30): sweep MA = 15..1000ms ===")
N_long = 360 * 256
sig20_long = [(10.0**(-50/20.0) if i < 300*256 else 10.0**(-30/20.0)) * unit_noise[i % 640] for i in range(N_long)]
for ma_ms in (15.0, 40.0, 75.0, 150.0, 300.0, 1000.0):
    es = measure_emask_trace(sig20_long, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, 15.0), ("LSM", P2+28, 75.0)])
    e0 = es[298]; einf = 61.7
    hops = [es[b] for b in (301, 304, 306, 309, 311)]
    r1 = (einf - hops[0]) / max(einf - e0, 1e-6)
    r2 = (einf - hops[1]) / max(einf - hops[0], 1e-6)
    r3 = (einf - hops[2]) / max(einf - hops[1], 1e-6)
    tau2 = -13.3333 / math.log(max(min(r2, 0.9999), 1e-6))
    tau3 = -13.3333 / math.log(max(min(r3, 0.9999), 1e-6))
    print(f"  MA={ma_ms:6.1f}ms | e0={e0:5.1f} | hops={[round(h,1) for h in hops]} | tau2={tau2:6.1f}ms tau3={tau3:6.1f}ms")

# =====================================================================
# 2. LONG SETTLE: sweep delta = 2, 5, 10, 20, 40, 60, 80 dB with stock (MA=75, MAF=15, MAR=75)
# AND with (MA=150, MAF=15, MAR=75) and (MA=75, MAF=15, MAR=40)!
# =====================================================================
print("\n=== 2. LONG SETTLE (step_blk=200): sweep delta_dB across (MA, MAF, MAR) ===")
N_l2 = 250 * 256
for (ma_ms, maf_ms, mar_db) in [(75.0, 15.0, 75.0), (150.0, 15.0, 75.0), (75.0, 15.0, 40.0), (75.0, 5.0, 75.0)]:
    print(f"\n--- MA={ma_ms}ms, MAF={maf_ms}ms, MAR={mar_db}dB ---")
    for d in (5, 10, 20, 40, 60):
        sig = [(10.0**((-30-d)/20.0) if i < 200*256 else 10.0**(-30/20.0)) * unit_noise[i % 640] for i in range(N_l2)]
        es = measure_emask_trace(sig, [("LSM", P2+7, ma_ms*1e-3), ("LSM", P2+27, maf_ms), ("LSM", P2+28, mar_db)])
        e0 = es[198]; einf = 61.7
        # hops after 200*256 (51200 = 80 * 640 exact!):
        # b201 (hop 1), b204 (hop 2), b206 (hop 3), b209 (hop 4)
        h = [es[b] for b in (201, 204, 206, 209, 211)]
        r1 = (einf - h[0]) / max(einf - e0, 1e-6)
        r2 = (einf - h[1]) / max(einf - h[0], 1e-6)
        r3 = (einf - h[2]) / max(einf - h[1], 1e-6)
        t1 = -13.3333 / math.log(max(min(r1, 0.9999), 1e-6))
        t2 = -13.3333 / math.log(max(min(r2, 0.9999), 1e-6))
        t3 = -13.3333 / math.log(max(min(r3, 0.9999), 1e-6))
        print(f"  d={d:2d}dB (e0={e0:5.1f}): h={[round(x,1) for x in h]} | t1={t1:5.1f} t2={t2:5.1f} t3={t3:5.1f}ms")

# =====================================================================
# 3. Inspect system_sounds_v100_Pdef ch2 spectrum at blk=18..66!
# Why did Oracle have E_mask < 22 dB at blk=52..67 while ours was > 22 dB?
# =====================================================================
print("\n=== 3. system_sounds_v100_Pdef ch2 640-pt DFT & sorted bin stats (blk 15..66) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef"
inp = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
ic = oracle.deinterleave(inp, 4)
# Convolve ch2 with TweeterResponse IR from Stage10bLSMPdef!
cfg2 = st0.cfg_c.ch[2]
ir = [cfg2.tweeter_ir[i] for i in range(1024)]
tg = cfg2.tweeter_gain
N_ss = 70 * 256
pa = [0.0] * N_ss
for n in range(N_ss):
    s = 0.0
    m = min(n + 1, 1024)
    for k in range(m):
        s += ic[2][n - k] * ir[k]
    pa[n] = s * tg
hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / 640.0)) for i in range(640)]
wnorm = sum(w*w for w in hann)
scale_pa = 1.0 / (2.0 * 640.0 * wnorm * 4e-10)
# Wait: vDSP_DFT_zrop has factor 2 on forward DFT! Check standard DFT scale = 2.0 / (640 * wnorm * 4e-10)!
# Actually in our C code: out_re^2+out_im^2 = 4 * |DFT|^2 -> * 1/(2*640*wnorm*4e-10) = 2 / (640*wnorm*4e-10) * |DFT|^2
# Wait: |DFT(cos)| = N/2 * w_mean -> standard power = 2 * |DFT|^2 / (N * wnorm) ? Let's use exact same factor as C:
# In C, vDSP_DFT_zrop returns 2 * X[k], so (re^2+im^2)/(2*640*wnorm*4e-10) = 2*|X[k]|^2/(640*wnorm*4e-10)!
for blk in (15, 20, 22, 25, 30, 40, 50, 55, 60, 62, 65):
    end = (blk + 1) * 256
    seg = [pa[end - 640 + i] * hann[i] if end - 640 + i >= 0 else 0.0 for i in range(640)]
    pwrs = []
    for k in range(40, 134): # 3000..10000 Hz
        re = sum(seg[n] * math.cos(2*math.pi*k*n/640.0) for n in range(640))
        im = sum(seg[n] * math.sin(2*math.pi*k*n/640.0) for n in range(640))
        pwrs.append(2.0 * (re*re + im*im) / (640.0 * wnorm * 4e-10))
    pwrs.sort()
    n75 = len(pwrs) - len(pwrs)//4
    n50 = len(pwrs) // 2
    spl_all = 10*math.log10(max(sum(pwrs), 1e-22)) + 14.0
    spl_75  = 10*math.log10(max(sum(pwrs[:n75]), 1e-22)) + 14.0
    spl_50  = 10*math.log10(max(sum(pwrs[:n50]), 1e-22)) + 14.0
    p75_max = 10*math.log10(max(pwrs[n75-1], 1e-22)) + 14.0
    p50_med = 10*math.log10(max(pwrs[n50], 1e-22)) + 14.0
    print(f"  blk={blk:2d}: all={spl_all:5.1f}  bot75_sum={spl_75:5.1f}  bot50_sum={spl_50:5.1f}  p75_bin={p75_max:5.1f}  p50_bin={p50_med:5.1f}")
