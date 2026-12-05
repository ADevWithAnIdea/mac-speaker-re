import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
N = 8192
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

def fade_in(n, L=2048):
    return 1.0 if n >= L else 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== 1. Block-by-block g2 on 150+600Hz (IgnLo=1, MaxAtt=30dB, v2=1.2) for v0 = 1.2, 2.6, 2.7, 2.8, 2.9, 3.0 ===")
a2 = 1.2 * v_lim / hv_steady(600.0)
for v0m in (1.2, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0):
    a0 = v0m * v_lim / hv_steady(150.0)
    x = [fade_in(n) * (a0*math.sin(2*math.pi*150.0*n/SR) + a2*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+23, 1.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)])
    gs = []
    for b in (6, 8, 10, 12, 16, 20, 24, 28):
        s0 = b * 256
        gs.append(f"b{b}:{proj_amp(yv, 600.0, s0, 320)/proj_amp(yu, 600.0, s0, 320):.4f}")
    print(f"  v0={v0m:.1f}: " + " ".join(gs))

print("\n=== 2. Check NO fade-in (start=512, steady) with FRel=20ms on 150+600Hz (IgnLo=1, MaxAtt=30dB, v2=1.2) ===")
for v0m in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 2.7, 2.8, 2.9, 3.0, 4.0, 5.0):
    a0 = v0m * v_lim / hv_steady(150.0)
    x = [0.0 if n < 512 else (a0*math.sin(2*math.pi*150.0*n/SR) + a2*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+23, 1.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 20.0)])
    s0 = 24 * 256
    g2 = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
    print(f"  v0={v0m:4.1f} (FRel=20ms): g2={g2:.5f}")

print("\n=== 3. Check 150+600Hz (IgnLo=1, MaxAtt=30dB, FRel=20ms) with v2=0.5 (SUB-THRESHOLD B2!!) ===")
a2_sub = 0.5 * v_lim / hv_steady(600.0)
for v0m in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
    a0 = v0m * v_lim / hv_steady(150.0)
    x = [fade_in(n) * (a0*math.sin(2*math.pi*150.0*n/SR) + a2_sub*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+23, 1.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 20.0)])
    s0 = 24 * 256
    g2 = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
    print(f"  v0={v0m:4.1f}, v2=0.5 (IgnLo=1): g2={g2:.5f}")
