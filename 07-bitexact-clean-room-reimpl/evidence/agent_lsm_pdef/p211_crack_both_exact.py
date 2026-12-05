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
        ("LSM", 1048587, 0.0),  # CR=0
        ("LSM", 1048580, 0.0),  # Peak=0
        ("LSM", 1048581, 0.0),  # Disp=0
        ("LSM", 1048582, 1.0),  # Vel=1
        ("LSM", 1048584, 0.0),  # Temp=0
    ]
    if extra_ovs:
        ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=bs, overrides=ovs_off), 4)[0]
    yv = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=bs, overrides=ovs_on), 4)[0]
    return yu, yv

# =====================================================================
# EXP A: Equal-velocity pairs (vi=1.5, vj=1.5) across ALL band pairs!
# Pure band centers: b0=150, b1=450, b2=600, b3=900, b4=1950 (k=1,3,4,6,13!)
# =====================================================================
print("=== EXP A: Equal-velocity pairs (vi=1.5*vl, vj=1.5*vl) across ALL band pairs (Rel=2000ms, MaxAtt=30) ===")
band_f = [150.0, 450.0, 600.0, 900.0, 1950.0]
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
ovs_a = [("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
         ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0)]

for i in range(5):
    for j in range(i+1, 5):
        fi, fj = band_f[i], band_f[j]
        ai = 1.5 * v_lim / hv_steady(fi)
        aj = 1.5 * v_lim / hv_steady(fj)
        x = [fade_in(n) * (ai * math.sin(2*math.pi*fi*n/SR) + aj * math.sin(2*math.pi*fj*n/SR)) for n in range(N)]
        yu, yv = run_vel(x, extra_ovs=ovs_a)
        i0, i1 = 6400, 6400 + 960
        gi = dft_tone(yv, fi, i0, i1) / dft_tone(yu, fi, i0, i1)
        gj = dft_tone(yv, fj, i0, i1) / dft_tone(yu, fj, i0, i1)
        print(f"  pair (b{i}={fi:4.0f}Hz, b{j}={fj:4.0f}Hz): g=({gi:.4f}, {gj:.4f})  c=({gi*1.5:.4f}, {gj*1.5:.4f})  ratio gi/gj={gi/gj:.4f}")

# Also test (b0=150, b2=600) with cosine vs sine AND with FastRel=LowRel=200ms!
print("\n=== EXP A2: (b0=150, b2=600) at 4 phases & with our own water-filler prediction ===")
ai = 1.5 * v_lim / hv_steady(150.0); aj = 1.5 * v_lim / hv_steady(600.0)
for ph in (0.0, math.pi/4, math.pi/2, math.pi):
    x = [fade_in(n) * (ai * math.sin(2*math.pi*150*n/SR) + aj * math.sin(2*math.pi*600*n/SR + ph)) for n in range(N)]
    yu, yv = run_vel(x, extra_ovs=ovs_a)
    i0, i1 = 6400, 6400 + 960
    gi = dft_tone(yv, 150.0, i0, i1) / dft_tone(yu, 150.0, i0, i1)
    gj = dft_tone(yv, 600.0, i0, i1) / dft_tone(yu, 600.0, i0, i1)
    print(f"  phase={ph:.2f}: g0={gi:.4f} (c0={gi*1.5:.4f}), g2={gj:.4f} (c2={gj*1.5:.4f})")

# =====================================================================
# EXP B: Block-by-block X-ray of 600 Hz overflow at gm*v/vl = 2.10 and 2.60!
# Check BOTH with all probes AND with ONLY 150/900/4500 probes (no 450 Hz)
# AND pure 450 Hz and 900 Hz across gm*v/vl = 1.8, 2.0, 2.2, 2.6, 3.0!
# =====================================================================
print("\n=== EXP B: Pure 450 Hz and 900 Hz overflow threshold (MaxAtt=11 dB, Rel=1000ms) ===")
for f_main, probes in [(450.0, [150.0, 600.0, 900.0, 4500.0]), (900.0, [150.0, 450.0, 600.0, 4500.0])]:
    hv_m = hv_steady(f_main)
    print(f"\n--- Pure {f_main} Hz ---")
    for gm_vr in (1.80, 1.95, 2.05, 2.20, 2.50, 2.70, 3.00):
        amp = gm_vr * v_lim / (0.28184 * hv_m)
        x_base = [fade_in(n) * amp * math.sin(2*math.pi*f_main*n/SR) for n in range(N)]
        x_prb = [x_base[n] + fade_in(n) * 1e-3 * sum(math.sin(2*math.pi*fp*n/SR) for fp in probes) for n in range(N)]
        ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
               ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
        yu0, yv0 = run_vel(x_base, extra_ovs=ovs)
        yu1, yv1 = run_vel(x_prb, extra_ovs=ovs)
        du = [yu1[i] - yu0[i] for i in range(N)]
        dv = [yv1[i] - yv0[i] for i in range(N)]
        i0, i1 = 6400, 6400 + 960
        gm = dft_tone(yv0, f_main, i0, i1) / dft_tone(yu0, f_main, i0, i1)
        gp = {fp: dft_tone(dv, fp, i0, i1) / dft_tone(du, fp, i0, i1) for fp in probes}
        print(f"  gm*v/vl={gm_vr:4.2f} | g_main={gm:.4f} | " + " ".join(f"g({int(fp)})={gp[fp]:.4f}" for fp in probes))

print("\n=== EXP B2: Block-by-block 600 Hz at gm*v/vl = 2.10 and 2.60 ===")
hv600 = hv_steady(600.0)
for gm_vr in (2.10, 2.60):
    amp = gm_vr * v_lim / (0.28184 * hv600)
    x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    x_prb = [x_base[n] + fade_in(n) * 1e-3 * sum(math.sin(2*math.pi*fp*n/SR) for fp in (150.0, 450.0, 900.0, 4500.0)) for n in range(N)]
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
           ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
    yu0, yv0 = run_vel(x_base, extra_ovs=ovs)
    yu1, yv1 = run_vel(x_prb, extra_ovs=ovs)
    du = [yu1[i] - yu0[i] for i in range(N)]
    dv = [yv1[i] - yv0[i] for i in range(N)]
    print(f"\n--- 600 Hz gm*v/vl = {gm_vr:.2f} block-by-block ---")
    for blk in (4, 6, 8, 10, 12, 16, 20, 24, 28, 32):
        i0 = blk * 256; i1 = i0 + 320
        if i1 > N: break
        g0 = dft_tone(dv, 150.0, i0, i1) / max(dft_tone(du, 150.0, i0, i1), 1e-12)
        g1 = dft_tone(dv, 450.0, i0, i1) / max(dft_tone(du, 450.0, i0, i1), 1e-12)
        g2 = dft_tone(yv0, 600.0, i0, i1) / max(dft_tone(yu0, 600.0, i0, i1), 1e-12)
        g3 = dft_tone(dv, 900.0, i0, i1) / max(dft_tone(du, 900.0, i0, i1), 1e-12)
        g4 = dft_tone(dv, 4500.0, i0, i1) / max(dft_tone(du, 4500.0, i0, i1), 1e-12)
        print(f"  blk={blk:2d}: g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f}")
