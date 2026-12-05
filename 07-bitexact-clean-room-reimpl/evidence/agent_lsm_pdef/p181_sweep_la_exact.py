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
g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0 = K*K + d1*K + w0_sq
bv0 = g0 * K / a0; a1 = 2.0 * (w0_sq - K*K) / a0; a2 = (K*K - d1*K + w0_sq) / a0
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1 * zm1 + a2 * zm1 * zm1)) * vfs

def fade_in(n, L=2048):
    return 1.0 if n >= L else 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_both(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    yp = oracle.deinterleave(st.process_interleaved(inp, 4, 256), 4)[0]
    return yo, yp

print("=== 1. Compare Oracle vs OUR C CODE on smooth fade-in pure tones (150..4500 Hz, IgnLo=0, IgnHi=0) ===")
for f in (150.0, 300.0, 450.0, 600.0, 900.0, 1950.0, 3000.0):
    amp = min(0.8, 2.0 * v_lim / hv_steady(f))
    x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
    ovs_u = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    ovs_v = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
             ("LSM", P0+23, 0.0), ("LSM", P0+24, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)]
    yu, _ = run_both(x, ovs_u)
    yo, yp = run_both(x, ovs_v)
    ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
    ro = math.sqrt(sum(yo[i]**2 for i in range(24*256, 24*256+1280)))
    rp = math.sqrt(sum(yp[i]**2 for i in range(24*256, 24*256+1280)))
    # SNR over steady state
    err = sum((yo[i]-yp[i])**2 for i in range(24*256, 24*256+1280))
    sig = sum(yo[i]**2 for i in range(24*256, 24*256+1280))
    snr = 10*math.log10(sig / max(err, 1e-30))
    print(f"  f={f:6.1f}: g_O={ro/ru:.6f}  g_P={rp/ru:.6f}  diff={ro/ru - rp/ru:+.6f}  steady_SNR={snr:6.2f} dB")

print("\n=== 2. Fine LA sweep on 600Hz@0.049 (v=2*vlim) ===")
amp = 2.0 * v_lim / hv_steady(600.0)
x6 = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
for la in (0, 16, 31, 32, 33, 40, 48, 56, 63, 64, 65, 96, 127, 128, 129):
    la_ms = la * 1000.0 / SR
    ovs_u = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048592, la_ms)]
    ovs_v = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
             ("LSM", P0+23, 0.0), ("LSM", P0+24, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0), ("LSM", 1048592, la_ms)]
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x6), z, z, z])
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_u), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_v), 4)[0]
    ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
    ro = math.sqrt(sum(yo[i]**2 for i in range(24*256, 24*256+1280)))
    print(f"  LA={la:3d} samp: g_O={ro/ru:.6f}")
