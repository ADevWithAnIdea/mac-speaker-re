import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; N = 8192; P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]; vfs = cfg.volts_full_scale

# Compute W_0..W_4 at 400 Hz!
FB_LEN = 320; FB_HALF = 160; df = SR / FB_LEN
ks = [int(round(cfg.band_centers[b] / df)) for b in range(5)]
W = [[0.0]*(FB_HALF+1) for _ in range(5)]
for k in range(FB_HALF+1):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b+1]:
                t = (k - ks[b]) / (ks[b+1] - ks[b])
                W[b][k] = 0.5 * (1.0 + math.cos(math.pi * t))
                W[b+1][k] = 0.5 * (1.0 - math.cos(math.pi * t))
                break
h_band = []
for b in range(5):
    hb = []
    for lag in range(-159, 161):
        s = W[b][0] + W[b][FB_HALF] * (-1.0 if (lag & 1) else 1.0)
        for k in range(1, FB_HALF):
            s += 2.0 * W[b][k] * math.cos(2.0 * math.pi * k * lag / FB_LEN)
        hb.append(s / FB_LEN)
    h_band.append(hb)

for f in (375.0, 400.0, 500.0, 521.0):
    ws = [sum(h_band[b][idx] * math.cos(2*math.pi*f*lag/SR) for idx, lag in enumerate(range(-159, 161))) for b in range(5)]
    print(f"f={f:5.1f}Hz: W = [{', '.join(f'{w:+.5f}' for w in ws)}]")

def fade_in(n, L=2048): return 1.0 if n >= L else 0.5*(1-math.cos(math.pi*n/L))
ovs_base = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]

print("\n=== Pure 400.0 Hz (CR=0, MaxAtt=11 dB) amp sweep: find EXACT jump amplitude! ===")
rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

hv400 = hv_steady(400.0)
for amp in (0.05, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 1.00):
    x = [fade_in(n)*amp*math.sin(2*math.pi*400.0*n/SR) for n in range(N)]
    z2 = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x), z2, z2, z2])
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    yv = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_base), 4)[0]
    ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 28*256)))
    rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 28*256)))
    v_rat = amp * hv400 / v_lim
    print(f"  amp={amp:4.2f} (v/vlim={v_rat:5.2f}, 0.2818*v/vlim={0.2818*v_rat:4.2f}): g={rv/ru:.5f}")
