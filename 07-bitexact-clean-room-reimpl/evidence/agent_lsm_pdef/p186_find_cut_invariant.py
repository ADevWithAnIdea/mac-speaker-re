import sys, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c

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

ws187 = [sum(h_band[b][idx] * math.cos(2.0*math.pi*187.5*lag/SR) for idx, lag in enumerate(range(-159, 161))) for b in range(5)]

def get_vw(amp, deg):
    ph = math.radians(deg)
    vw = []
    for b in range(5):
        z1 = z2 = 0.0
        vb = []
        for i in range(448):
            t_in = 12*256 - 352 + i
            u = amp * ws187[b] * math.sin(2.0*math.pi*187.5*t_in/SR + ph)
            vv = u * vfs
            y = bv0 * vv + z1
            z1 = -a1_c * y + z2
            z2 = -bv0 * vv - a2_c * y
            if i >= 160:
                vb.append(y / v_lim)
        vw.append(vb)
    return vw

CUT = {0, 5, 80, 85, 150, 155, 160, 165, 170, 175}
print("=== For EVERY phi=0..175 at amp=0.65, check what is UNIQUE to CUT={0,5,80,85,150..175}! ===")
# Check 1: indices i in 0..287 where |v0[i]| < 1.0 < |v_tot[i]|
# Check 2: max |v_tot[i]| in [0..287], and ALSO check LOCAL MAXIMA (peaks) of |v_tot[i]|!
# Check 3: check i in [0..31], [0..63], [256..287], AND check ZERO-INIT v_win[0..447] (before i=160 too!)
for deg in range(0, 180, 5):
    vw = get_vw(0.65, deg)
    vt = [sum(vw[b][i] for b in range(5)) for i in range(288)]
    # Check 8 sub-blocks of 32 samples (or 9 sub-blocks of 32 samples in 0..287)!
    sb_peaks = []
    for sb in range(9):
        i_max = max(range(sb*32, (sb+1)*32), key=lambda i: abs(vt[i]))
        sb_peaks.append((sb, i_max, round(abs(vw[0][i_max]), 3), round(abs(vt[i_max]), 3)))
    # Check if ANY sub-block peak has |v0| < 1 < |vt| OR check i=0..287 peaks
    hits = [i for i in range(288) if abs(vw[0][i]) < 1.0 and abs(vt[i]) > 1.0]
    # Check local extrema of |vt|
    tag = "CUT  " if deg in CUT else "     "
    # Check v_tot at i=0, 32, 64, 128, 160, 192, 224, 255, 256, 287
    print(f"phi={deg:3d} {tag}: hits={hits} | vt[0]={vt[0]:+.2f} vt[31]={vt[31]:+.2f} vt[255]={vt[255]:+.2f} vt[287]={vt[287]:+.2f}")
