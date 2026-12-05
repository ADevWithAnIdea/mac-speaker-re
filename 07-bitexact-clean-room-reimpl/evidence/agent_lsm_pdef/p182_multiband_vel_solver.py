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

def run_both(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    yp = oracle.deinterleave(st.process_interleaved(inp, 4, 256), 4)[0]
    return yo, yp

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== 1. PURE TWO-BAND (NO BAND 0!): 450 Hz (pure B1) + 900 Hz (pure B3), smooth fade-in ===")
# Set a3 so v3 = 1.2 * v_lim; sweep a1 so v1 = 0.0 .. 3.0 * v_lim!
a3_base = 1.2 * v_lim / hv_steady(900.0)
for v1_mul in (0.0, 0.3, 0.6, 0.9, 1.2, 1.8, 2.5, 4.0):
    a1 = v1_mul * v_lim / hv_steady(450.0)
    x = [fade_in(n) * (a1*math.sin(2*math.pi*450.0*n/SR) + a3_base*math.sin(2*math.pi*900.0*n/SR)) for n in range(N)]
    ovs_u = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    ovs_v = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
             ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)]
    yu, _ = run_both(x, ovs_u)
    yo, yp = run_both(x, ovs_v)
    s0 = 24 * 256
    g1_o = proj_amp(yo, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280) if a1 > 0 else 1.0
    g3_o = proj_amp(yo, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    g1_p = proj_amp(yp, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280) if a1 > 0 else 1.0
    g3_p = proj_amp(yp, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    err = sum((yo[i]-yp[i])**2 for i in range(s0, s0+1280))
    sig = sum(yo[i]**2 for i in range(s0, s0+1280))
    snr = 10*math.log10(sig / max(err, 1e-30))
    print(f"  v1={v1_mul:3.1f}, v3=1.2: O=(g1={g1_o:.5f}, g3={g3_o:.5f})  P=(g1={g1_p:.5f}, g3={g3_p:.5f})  SNR={snr:5.1f} dB")

print("\n=== 2. SAME TWO-BAND 450+900Hz WITH MaxVelAtten=11 dB (default!) ===")
for v1_mul in (0.6, 1.2, 2.5, 4.0, 6.0):
    a1 = v1_mul * v_lim / hv_steady(450.0)
    x = [fade_in(n) * (a1*math.sin(2*math.pi*450.0*n/SR) + a3_base*math.sin(2*math.pi*900.0*n/SR)) for n in range(N)]
    ovs_u = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    ovs_v = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
             ("LSM", 1048577, 200.0)]
    yu, _ = run_both(x, ovs_u)
    yo, yp = run_both(x, ovs_v)
    s0 = 24 * 256
    g1_o = proj_amp(yo, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3_o = proj_amp(yo, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    g1_p = proj_amp(yp, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g3_p = proj_amp(yp, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
    print(f"  v1={v1_mul:3.1f}, v3=1.2 (11dB): O=(g1={g1_o:.5f}, g3={g3_o:.5f})  P=(g1={g1_p:.5f}, g3={g3_p:.5f})")

print("\n=== 3. NOW 150 Hz (pure B0) + 600 Hz (pure B2), smooth fade-in, IgnLo=0 & 1 ===")
a2_base = 1.2 * v_lim / hv_steady(600.0)
for ign_lo in (0, 1):
    print(f"\n--- 150+600Hz fade-in IgnLo={ign_lo} (v2=1.2) ---")
    for v0_mul in (0.0, 0.3, 0.6, 0.9, 1.2, 1.8, 3.0, 5.0, 7.0):
        a0 = v0_mul * v_lim / hv_steady(150.0)
        x = [fade_in(n) * (a0*math.sin(2*math.pi*150.0*n/SR) + a2_base*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
        ovs_u = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
        ovs_v = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                 ("LSM", P0+23, float(ign_lo)), ("LSM", 1048577, 200.0)]
        yu, _ = run_both(x, ovs_u)
        yo, yp = run_both(x, ovs_v)
        s0 = 24 * 256
        g0_o = proj_amp(yo, 150.0, s0, 1280) / proj_amp(yu, 150.0, s0, 1280) if a0 > 0 else 1.0
        g2_o = proj_amp(yo, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
        g0_p = proj_amp(yp, 150.0, s0, 1280) / proj_amp(yu, 150.0, s0, 1280) if a0 > 0 else 1.0
        g2_p = proj_amp(yp, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
        print(f"  v0={v0_mul:3.1f}, v2=1.2: O=(g0={g0_o:.5f}, g2={g2_o:.5f})  P=(g0={g0_p:.5f}, g2={g2_p:.5f})")
