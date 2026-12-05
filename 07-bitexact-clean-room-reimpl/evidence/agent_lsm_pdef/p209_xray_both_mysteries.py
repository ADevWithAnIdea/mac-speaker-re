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

# Print exact W_0..W_4 at 150, 400, 450, 600, 1500, 4500 Hz
FB_LEN = 320; FB_HALF = 160; df = SR / FB_LEN
ks = [int(round(cfg.band_centers[b] / df)) for b in range(5)]
print("BandCenters:", [round(cfg.band_centers[b], 1) for b in range(5)], "ks:", ks)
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
for f in (150.0, 400.0, 450.0, 600.0, 1500.0, 4500.0):
    ws = [sum(h_band[b][idx] * math.cos(2*math.pi*f*lag/SR) for idx, lag in enumerate(range(-159, 161))) for b in range(5)]
    print(f"  f={f:6.1f}Hz: W = [{', '.join(f'{w:+.5f}' for w in ws)}]")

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
# MYSTERY A1: Pure 600 Hz (EXACT band 2 center: W2=1.0, all others 0.0!)
# Does 600 Hz ALSO cut g0,g1,g3,g4 when gmin*v/vl > 2.0?!
# =====================================================================
print("\n=== MYSTERY A1: Pure 600 Hz (W2=1.00000 exact!) with MaxAtt=11 dB (gmin=0.28184) ===")
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
hv600 = hv_steady(600.0)
for amp in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.80):
    x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    x_prb = [
        x_base[n] + fade_in(n) * 1e-3 * (
            math.sin(2*math.pi*150.0*n/SR)
            + math.sin(2*math.pi*450.0*n/SR)
            + math.sin(2*math.pi*900.0*n/SR)
            + math.sin(2*math.pi*4500.0*n/SR)
        ) for n in range(N)
    ]
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
           ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
    yu0, yv0 = run_vel(x_base, extra_ovs=ovs)
    yu1, yv1 = run_vel(x_prb, extra_ovs=ovs)
    du = [yu1[i] - yu0[i] for i in range(N)]
    dv = [yv1[i] - yv0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g0 = dft_tone(dv, 150.0, i0, i1) / dft_tone(du, 150.0, i0, i1)
    g1 = dft_tone(dv, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g2 = dft_tone(yv0, 600.0, i0, i1) / dft_tone(yu0, 600.0, i0, i1)
    g3 = dft_tone(dv, 900.0, i0, i1) / dft_tone(du, 900.0, i0, i1)
    g4 = dft_tone(dv, 4500.0, i0, i1) / dft_tone(du, 4500.0, i0, i1)
    vr = amp * hv600 / v_lim
    print(f"  amp={amp:4.2f} v/vl={vr:5.2f} gm*v/vl={vr*0.28184:4.2f} | g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f}")

# =====================================================================
# MYSTERY A2: Pure 400 Hz with SLOW release (1000ms) -> read exact g0..g4!
# =====================================================================
print("\n=== MYSTERY A2: Pure 400 Hz with FastRel=LowRel=1000ms, MaxAtt=11 dB ===")
hv400 = hv_steady(400.0)
for amp in (0.14, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.32, 0.40):
    x_base = [fade_in(n) * amp * math.sin(2*math.pi*400.0*n/SR) for n in range(N)]
    x_prb = [
        x_base[n] + fade_in(n) * 1e-3 * (
            math.sin(2*math.pi*150.0*n/SR)
            + math.sin(2*math.pi*450.0*n/SR)
            + math.sin(2*math.pi*600.0*n/SR)
            + math.sin(2*math.pi*900.0*n/SR)
            + math.sin(2*math.pi*4500.0*n/SR)
        ) for n in range(N)
    ]
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
           ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
    yu0, yv0 = run_vel(x_base, extra_ovs=ovs)
    yu1, yv1 = run_vel(x_prb, extra_ovs=ovs)
    du = [yu1[i] - yu0[i] for i in range(N)]
    dv = [yv1[i] - yv0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g0 = dft_tone(dv, 150.0, i0, i1) / dft_tone(du, 150.0, i0, i1)
    g1 = dft_tone(dv, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g2 = dft_tone(dv, 600.0, i0, i1) / dft_tone(du, 600.0, i0, i1)
    g3 = dft_tone(dv, 900.0, i0, i1) / dft_tone(du, 900.0, i0, i1)
    g4 = dft_tone(dv, 4500.0, i0, i1) / dft_tone(du, 4500.0, i0, i1)
    g400 = dft_tone(yv0, 400.0, i0, i1) / dft_tone(yu0, 400.0, i0, i1)
    vr = amp * hv400 / v_lim
    print(f"  amp={amp:4.2f} v/vl={vr:5.2f} gm*v/vl={vr*0.28184:4.2f} | g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f} | g400={g400:.4f}")

# =====================================================================
# MYSTERY B: Single-step exact solver probe starting from (g0_init=0.40, g2_init=1.00)
# Freeze release at 2000ms!
# Phase 1 (0..2559): 150 Hz with v0 = 2.5*v_lim -> sets g0 ≈ 0.400, g2 = 1.000
# Gap (2560..3071): silent (just 1e-3 probes) -> read exact g0_init!
# Phase 2 (3072..5119): smooth-windowed 150 Hz + 600 Hz with exact (v0, v2)
# Measure exact (g0_new, g2_new) right after Phase 2 settles!
# =====================================================================
print("\n=== MYSTERY B: Single-step solver from (g0_init~0.40, g2_init=1.00) with Rel=2000ms ===")
hv150 = hv_steady(150.0)
N_b = 6400
for (v0_r, v2_r) in [(1.0, 1.0), (2.0, 0.5), (0.5, 2.0), (1.5, 1.5), (1.0, 0.5), (2.0, 1.5), (0.0, 2.0)]:
    x = []
    a150_p1 = 2.5 * v_lim / hv150
    a150_p2 = v0_r * v_lim / hv150
    a600_p2 = v2_r * v_lim / hv600
    for n in range(N_b):
        if n < 2560:
            env = min(1.0, n / 512.0) * min(1.0, (2560 - n) / 256.0)
            s = env * a150_p1 * math.sin(2*math.pi*150.0*n/SR)
        elif n < 3072:
            s = 0.0
        else:
            env = min(1.0, (n - 3072) / 512.0)
            s = env * (a150_p2 * math.sin(2*math.pi*150.0*n/SR) + a600_p2 * math.sin(2*math.pi*600.0*n/SR))
        s += 1e-3 * (math.sin(2*math.pi*150.0*n/SR) + math.sin(2*math.pi*600.0*n/SR))
        x.append(s)
    ovs = [("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0),
           ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0)]
    yu, yv = run_vel(x, extra_ovs=ovs)
    # Read g0_pre during gap (out 2900..3220)
    g0_pre = dft_tone(yv, 150.0, 2944, 2944 + 320) / dft_tone(yu, 150.0, 2944, 2944 + 320)
    g2_pre = dft_tone(yv, 600.0, 2944, 2944 + 320) / dft_tone(yu, 600.0, 2944, 2944 + 320)
    # Read g0_post, g2_post after phase 2 settles (out 4800..5760)
    g0_post = dft_tone(yv, 150.0, 4800, 4800 + 960) / dft_tone(yu, 150.0, 4800, 4800 + 960)
    g2_post = dft_tone(yv, 600.0, 4800, 4800 + 960) / dft_tone(yu, 600.0, 4800, 4800 + 960)
    # Compute predicted peak v = g0_post*v0_r + g2_post*v2_r (note: sin(150t)+sin(600t) peak is NOT v0+v2! Check exact peak!)
    pk_rat = max(abs(g0_post*v0_r*math.sin(2*math.pi*150*k/SR) + g2_post*v2_r*math.sin(2*math.pi*600*k/SR)) for k in range(320))
    # Also test exact cosine phase so peaks align at t=0!
    print(f"  (v0={v0_r:.1f}, v2={v2_r:.1f}) | pre=({g0_pre:.4f}, {g2_pre:.4f}) -> post=({g0_post:.4f}, {g2_post:.4f}) | c_post=({g0_post*v0_r:.4f}, {g2_post*v2_r:.4f}) pk={pk_rat:.4f}")
