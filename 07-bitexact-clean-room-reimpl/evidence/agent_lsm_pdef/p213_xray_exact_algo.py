import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

def dft_tone(sig, f, i0, i1):
    re = im = 0.0
    w = 2.0 * math.pi * f / SR
    for i in range(i0, i1):
        re += sig[i] * math.cos(w * i)
        im += sig[i] * math.sin(w * i)
    return math.hypot(re, im)

def run_vel(x, extra_ovs=None, bs=256):
    N = len(x)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x), z, z, z])
    ovs_off = [("LSM", 1048587, 0.0)]
    ovs_on = [
        ("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
    ]
    if extra_ovs: ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=bs, overrides=ovs_off), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=bs, overrides=ovs_on), 4)[0]
    return yu, yo

# =====================================================================
# 1. 150 + 600 Hz ph=0.00 block-by-block with Rel=2000ms vs Rel=50ms!
# =====================================================================
print("=== 1. 150 + 600 Hz ph=0.00 block-by-block (Rel=2000ms vs Rel=50ms) ===")
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
ai = 1.5 * v_lim / hv_steady(150.0); aj = 1.5 * v_lim / hv_steady(600.0)
x = [fade_in(n) * (ai * math.sin(2*math.pi*150*n/SR) + aj * math.sin(2*math.pi*600*n/SR)) for n in range(N)]
for rel in (50.0, 200.0, 2000.0):
    ovs = [("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
           ("LSM", 1048577, rel), ("LSM", 1048594, rel)]
    yu, yo = run_vel(x, extra_ovs=ovs)
    print(f"\n--- Rel = {rel} ms ---")
    for blk in (4, 6, 8, 10, 12, 16, 20, 25, 30):
        i0 = blk * 256; i1 = i0 + 320
        g0 = dft_tone(yo, 150.0, i0, i1) / max(dft_tone(yu, 150.0, i0, i1), 1e-12)
        g2 = dft_tone(yo, 600.0, i0, i1) / max(dft_tone(yu, 600.0, i0, i1), 1e-12)
        print(f"  blk={blk:2d}: g0={g0:.4f} (c0={g0*1.5:.4f})  g2={g2:.4f} (c2={g2*1.5:.4f})")

# =====================================================================
# 2. 600 Hz gm*v/vl = 2.10 with ONLY 450+900 probes at different ratios!
# =====================================================================
print("\n=== 2. 600 Hz gm*v/vl = 2.10 with 450+900 probes at different ratios (MaxAtt=11, Rel=1000) ===")
hv600 = hv_steady(600.0)
amp = 2.10 * v_lim / (0.28184 * hv600)
x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
ovs_11 = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
          ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
yu0, yo0 = run_vel(x_base, extra_ovs=ovs_11)
for (r1, r3) in [(1.0, 0.0), (1.0, 1.0), (1.0, 2.5), (1.0, 5.0), (0.0, 1.0)]:
    x_p = [x_base[n] + fade_in(n) * 1e-4 * (r1 * math.sin(2*math.pi*450*n/SR) + r3 * math.sin(2*math.pi*900*n/SR)) for n in range(N)]
    yu1, yo1 = run_vel(x_p, extra_ovs=ovs_11)
    du = [yu1[i] - yu0[i] for i in range(N)]
    do = [yo1[i] - yo0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g1 = dft_tone(do, 450.0, i0, i1) / max(dft_tone(du, 450.0, i0, i1), 1e-12) if r1 > 0 else float("nan")
    g3 = dft_tone(do, 900.0, i0, i1) / max(dft_tone(du, 900.0, i0, i1), 1e-12) if r3 > 0 else float("nan")
    v1_rel = r1 * hv_steady(450.0); v3_rel = r3 * hv_steady(900.0)
    print(f"  (r1={r1:.1f}, r3={r3:.1f}) v1/v3={v1_rel/(v3_rel+1e-9):.2f} -> g1={g1:.4f}  g3={g3:.4f}")

# =====================================================================
# 3. Check 400 Hz (ZERO probes!) with MaxAtt = 6, 11, 14 dB and IgnLo=1:
# find EXACT threshold of jump from 0.270 -> 0.351!
# =====================================================================
print("\n=== 3. Pure 400 Hz (ZERO probes, IgnLo=1) jump threshold vs MaxAtt=6, 11, 14 dB ===")
hv400 = hv_steady(400.0)
for max_att in (6.0, 11.0, 14.0):
    gmin = 10.0**(-max_att/20.0)
    print(f"\n--- MaxAtt = {max_att} dB (gmin={gmin:.5f}) ---")
    for gm_vr in (1.70, 1.80, 1.85, 1.90, 1.92, 1.95, 2.00, 2.10, 2.50):
        amp = gm_vr * v_lim / (gmin * hv400)
        x4 = [fade_in(n) * amp * math.sin(2*math.pi*400.0*n/SR) for n in range(N)]
        ovs = [("LSM", P0 + 22, max_att), ("LSM", P0 + 23, 1.0), ("LSM", P0 + 24, 1.0),
               ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
        yu, yo = run_vel(x4, extra_ovs=ovs)
        i0, i1 = 6400, 6400 + 960
        g400 = dft_tone(yo, 400.0, i0, i1) / dft_tone(yu, 400.0, i0, i1)
        # Reconstruct g2 assuming g0=1.0, g1=gmin*0.994 (0.2802/0.2818):
        # g400 = 0.09908*1.0 + 1.01465*g1 - 0.12433*g2
        g1_est = gmin * 0.994
        g2_est = (0.09908 + 1.01465 * g1_est - g400) / 0.12433
        print(f"  gm*v/vl={gm_vr:4.2f} (v/vl={gm_vr/gmin:5.2f}) | g400={g400:.5f} -> g2_est={g2_est:.4f}")
