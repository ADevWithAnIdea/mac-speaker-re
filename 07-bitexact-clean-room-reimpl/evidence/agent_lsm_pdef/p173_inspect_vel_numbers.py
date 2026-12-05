import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(params)
cfg = st.cfg_c.ch[0]

# Compute exact H_v(f) and W_b(f) at 187.5 Hz and 521 Hz and 150 Hz and 600 Hz
rdc = cfg.rdc_ohms
bl = cfg.bl_tm
mms = cfg.mms_grams * 1e-3
rms = cfg.rms_kg_s
kms = cfg.kms_n_m
vfs = cfg.volts_full_scale
v_lim = cfg.velocity_limit[0]
g_min = 10.0 ** (-cfg.max_vel_atten_db / 20.0)

g0 = bl / (rdc * mms)
d1 = (rms + bl*bl/rdc) / mms
w0_sq = kms / mms
K = 2.0 * SR
a0 = K*K + d1*K + w0_sq
bv0 = g0 * K / a0
a1 = 2.0 * (w0_sq - K*K) / a0
a2 = (K*K - d1*K + w0_sq) / a0

def Hv_resp(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    zm2 = zm1 * zm1
    return (bv0 - bv0 * zm2) / (1.0 + a1 * zm1 + a2 * zm2)

# Build 320-tap h_band[0..4]
FB_LEN = 320
FB_HALF = 160
df = SR / FB_LEN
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

def Hb_resp(b, f):
    # Symmetric around lag=0 (index 159), return real response (zero-phase)
    s = 0.0
    for idx, lag in enumerate(range(-159, 161)):
        s += h_band[b][idx] * math.cos(2.0 * math.pi * f * lag / SR)
    return s

print(f"ch0: vfs={vfs:.6f}, v_lim={v_lim:.6f}, g_min={g_min:.6f}, band_centers={[cfg.band_centers[b] for b in range(5)]}, ks={ks}")
for f in (100.0, 150.0, 187.5, 200.0, 521.0, 600.0):
    hv = abs(Hv_resp(f)) * vfs
    ws = [Hb_resp(b, f) for b in range(5)]
    print(f"\nf={f:6.1f} Hz: |Hv|*vfs = {hv:.6f} m/s per fullscale (v/v_lim per unit amp = {hv/v_lim:.4f})")
    print(f"  W_b = [{', '.join(f'{w:+.5f}' for w in ws)}]  sum={sum(ws):.6f}")
    if f == 187.5:
        for amp in (0.30, 0.35, 0.50, 0.72, 0.73, 0.75, 1.00, 1.50):
            vt = amp * hv
            vbs = [vt * w for w in ws]
            print(f"  amp={amp:4.2f}: v_tot/vlim={vt/v_lim:6.3f}  v0/vlim={vbs[0]/v_lim:6.3f}  v1/vlim={vbs[1]/v_lim:6.3f}  v2/vlim={vbs[2]/v_lim:+.3f}  (v1+v2)/vlim={(vbs[1]+vbs[2])/v_lim:.3f}  v_tot={vt:.5f}")
    if f == 521.0:
        for amp in (0.10, 0.20, 0.40, 0.80):
            vt = amp * hv
            vbs = [vt * w for w in ws]
            print(f"  amp={amp:4.2f}: v_tot/vlim={vt/v_lim:6.3f}  vb/vlim=[{', '.join(f'{v/v_lim:+.3f}' for v in vbs)}]")
