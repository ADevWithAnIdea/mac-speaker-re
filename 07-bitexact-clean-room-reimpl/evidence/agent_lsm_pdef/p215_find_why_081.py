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

N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
ai = 1.5 * v_lim / hv_steady(150.0); aj = 1.5 * v_lim / hv_steady(600.0)
x = [fade_in(n) * (ai * math.sin(2*math.pi*150*n/SR) + aj * math.sin(2*math.pi*600*n/SR)) for n in range(N)]
z = array.array("f", [0.0]*N)
inp = oracle.interleave([array.array("f", x), z, z, z])
ovs_off = [("LSM", 1048587, 0.0)]
ovs_on = [
    ("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
    ("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
    ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0),
]
yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=ovs_off), 4)[0]
yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_on), 4)[0]

# Compute CONTINUOUS H_v(z) on yo (the ACTUAL Oracle output!) and on yu!
def run_hv(sig):
    z1 = z2 = 0.0; out = []
    for s in sig:
        vv = s * vfs
        y = bv0 * vv + z1
        z1 = -a1_c * y + z2
        z2 = -bv0 * vv - a2_c * y
        out.append(y)
    return out

vo = run_hv(yo)
for blk in range(18, 32):
    i0 = blk * 256; i1 = i0 + 256
    g0 = dft_tone(yo, 150.0, i0, i0+320) / max(dft_tone(yu, 150.0, i0, i0+320), 1e-12)
    g2 = dft_tone(yo, 600.0, i0, i0+320) / max(dft_tone(yu, 600.0, i0, i0+320), 1e-12)
    pk_vo = max(abs(vo[k]) for k in range(i0, i1)) / v_lim
    print(f"  blk={blk:2d}: g0={g0:.5f}  g2={g2:.5f}  c0+c2={1.5*(g0+g2):.4f}  ACTUAL |v_oracle|/v_lim={pk_vo:.5f}")
