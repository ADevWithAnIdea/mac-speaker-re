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

print("=== 1. 450+900Hz (v1=1.2, v3=1.2, MaxAtt=30dB): effect of FRel and phase! ===")
a1 = 1.2 * v_lim / hv_steady(450.0)
a3 = 1.2 * v_lim / hv_steady(900.0)
for frel in (20.0, 200.0, 1000.0, 10000.0):
    x = [fade_in(n) * (a1*math.sin(2*math.pi*450.0*n/SR) + a3*math.sin(2*math.pi*900.0*n/SR)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+22, 30.0), ("LSM", 1048577, frel)])
    s0 = 24 * 256
    g1 = proj_amp(yv, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3 = proj_amp(yv, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    print(f"  FRel={frel:7.1f}: g1={g1:.5f}  g3={g3:.5f}")

# Also test relative phase between 450 and 900 Hz!
print("\n--- 450+900Hz (v1=1.2, v3=1.2, MaxAtt=30dB, FRel=200ms) vs relative phase of 900Hz ---")
for deg in (0, 45, 90, 135, 180):
    ph = math.radians(deg)
    x = [fade_in(n) * (a1*math.sin(2*math.pi*450.0*n/SR) + a3*math.sin(2*math.pi*900.0*n/SR + ph)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)])
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=[("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)])
    z = array.array("f", [0.0]*N)
    yp = oracle.deinterleave(st.process_interleaved(oracle.interleave([array.array("f", x), z, z, z]), 4, 256), 4)[0]
    s0 = 24 * 256
    g1_o = proj_amp(yv, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3_o = proj_amp(yv, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    g1_p = proj_amp(yp, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3_p = proj_amp(yp, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    print(f"  dphi={deg:3d}: O=(g1={g1_o:.5f}, g3={g3_o:.5f})  P=(g1={g1_p:.5f}, g3={g3_p:.5f})")

print("\n=== 2. 150+600Hz (IgnLo=1, v2=1.2): sweep v0=1.2..5.0 across MaxVelAtten=6, 11, 20, 30 dB! ===")
a2 = 1.2 * v_lim / hv_steady(600.0)
for mva in (6.0, 11.0, 20.0, 30.0):
    row = []
    for v0m in (1.2, 1.8, 2.2, 2.6, 3.0, 4.0, 5.0):
        a0 = v0m * v_lim / hv_steady(150.0)
        x = [fade_in(n) * (a0*math.sin(2*math.pi*150.0*n/SR) + a2*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                         ("LSM", P0+23, 1.0), ("LSM", P0+22, mva), ("LSM", 1048577, 200.0)])
        s0 = 24 * 256
        g2 = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
        row.append(f"v0={v0m:.1f}:{g2:.4f}")
    print(f"  MaxAtt={mva:4.1f}dB: " + "  ".join(row))

print("\n=== 3. 150+600Hz (IgnLo=0, v0=1.2, v2=1.2): effect of LowBandReleaseTime (100 vs 200 ms)! ===")
a0 = 1.2 * v_lim / hv_steady(150.0)
x = [fade_in(n) * (a0*math.sin(2*math.pi*150.0*n/SR) + a2*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
for lrel in (100.0, 200.0, 1000.0):
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+23, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0), ("LSM", 1048594, lrel)])
    s0 = 24 * 256
    g0 = proj_amp(yv, 150.0, s0, 1280) / proj_amp(yu, 150.0, s0, 1280)
    g2 = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
    print(f"  LowRel={lrel:6.1f}ms: g0={g0:.5f}  g2={g2:.5f}")

print("\n=== 4. 450+900Hz (v1=2.5, v3=1.2): sweep MaxVelAtten=6, 11, 15, 30 dB ===")
a1_25 = 2.5 * v_lim / hv_steady(450.0)
x = [fade_in(n) * (a1_25*math.sin(2*math.pi*450.0*n/SR) + a3*math.sin(2*math.pi*900.0*n/SR)) for n in range(N)]
yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
for mva in (6.0, 11.0, 15.0, 30.0):
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+22, mva), ("LSM", 1048577, 200.0)])
    s0 = 24 * 256
    g1 = proj_amp(yv, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3 = proj_amp(yv, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    print(f"  MaxAtt={mva:4.1f}dB (gmin={10**(-mva/20):.4f}): g1={g1:.5f}  g3={g3:.5f}")
