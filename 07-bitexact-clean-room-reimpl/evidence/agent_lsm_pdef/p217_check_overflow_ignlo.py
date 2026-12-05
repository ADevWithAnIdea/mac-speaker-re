import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]; vfs = cfg.volts_full_scale
rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

def dft_tone(sig, f, i0, i1):
    re = im = 0.0; w = 2.0 * math.pi * f / SR
    for i in range(i0, i1):
        re += sig[i] * math.cos(w * i); im += sig[i] * math.sin(w * i)
    return math.hypot(re, im)

def run_vel(x, extra_ovs=None):
    N = len(x); z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x), z, z, z])
    ovs_off = [("LSM", 1048587, 0.0)]
    ovs_on = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
              ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
    if extra_ovs: ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]
    return yu, yo

N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
hv150 = hv_steady(150.0)
print("=== Strong 150 Hz (v0 = 1.5..6.0 * v_lim) with VelocityIgnoreLowBand=1 + tiny 600 Hz probe ===")
for vr in (1.5, 2.0, 2.5, 3.0, 4.0, 6.0):
    amp = vr * v_lim / hv150
    x_base = [fade_in(n) * amp * math.sin(2*math.pi*150*n/SR) for n in range(N)]
    x_prb = [x_base[n] + fade_in(n) * 1e-3 * (math.sin(2*math.pi*450*n/SR) + math.sin(2*math.pi*600*n/SR) + math.sin(2*math.pi*900*n/SR)) for n in range(N)]
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 1.0), ("LSM", P0 + 24, 1.0)]
    yu0, yo0 = run_vel(x_base, extra_ovs=ovs)
    yu1, yo1 = run_vel(x_prb, extra_ovs=ovs)
    du = [yu1[i] - yu0[i] for i in range(N)]; do = [yo1[i] - yo0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g0 = dft_tone(yo0, 150.0, i0, i1) / dft_tone(yu0, 150.0, i0, i1)
    g1 = dft_tone(do, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g2 = dft_tone(do, 600.0, i0, i1) / dft_tone(du, 600.0, i0, i1)
    g3 = dft_tone(do, 900.0, i0, i1) / dft_tone(du, 900.0, i0, i1)
    print(f"  v0/vl={vr:3.1f}: g0={g0:.4f}  g1={g1:.4f}  g2={g2:.4f}  g3={g3:.4f}")

print("\n=== Strong 400 Hz (v1*gmin = 2.5*vl) + real 900 Hz tone (v3 = 0.5*vl) with MaxAtt=11, IgnLo=1 ===")
hv400 = hv_steady(400.0); hv900 = hv_steady(900.0)
for gm_vr in (1.5, 1.85, 1.95, 2.1, 2.5, 3.0):
    a400 = gm_vr * v_lim / (0.28184 * hv400)
    a900 = 0.5 * v_lim / hv900
    x = [fade_in(n) * (a400 * math.sin(2*math.pi*400*n/SR) + a900 * math.sin(2*math.pi*900*n/SR)) for n in range(N)]
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 1.0), ("LSM", P0 + 24, 1.0),
           ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
    yu, yo = run_vel(x, extra_ovs=ovs)
    i0, i1 = 6400, 6400 + 960
    g400 = dft_tone(yo, 400.0, i0, i1) / dft_tone(yu, 400.0, i0, i1)
    g900 = dft_tone(yo, 900.0, i0, i1) / dft_tone(yu, 900.0, i0, i1)
    print(f"  400Hz gm*v/vl={gm_vr:4.2f} + 900Hz(0.5*vl): g400={g400:.4f}  g900={g900:.4f}")
