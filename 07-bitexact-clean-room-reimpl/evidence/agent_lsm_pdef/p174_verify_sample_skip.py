import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
N = 4096
P0 = 1034 * 1024

params = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(params)
cfg = st.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

# Build H_v biquad
rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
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
    return (bv0 - bv0 * zm1 * zm1) / (1.0 + a1 * zm1 + a2 * zm1 * zm1)

# Build exact 320-tap h_band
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
    return sum(h_band[b][idx] * math.cos(2.0 * math.pi * f * lag / SR) for idx, lag in enumerate(range(-159, 161)))

hv187 = Hv_resp(187.5) * vfs
ws187 = [Hb_resp(b, 187.5) for b in range(5)]
hv_mag = abs(hv187)
hv_ang = math.atan2(hv187.imag, hv187.real)
print(f"187.5 Hz: |Hv|*vfs={hv_mag:.6f}, phase={math.degrees(hv_ang):.3f} deg, W0={ws187[0]:.6f}")

print("\n=== CHECK 1: For 187.5 Hz phi=0, samples where |v_tot| > v_lim AND |v_0| < v_lim ===")
# Steady-state v_tot[n] = amp * hv_mag * sin(2*pi*187.5*n/SR + hv_ang)
# Note: in a 256-sample cycle, check ALL n in 0..255!
for amp in (0.30, 0.35, 0.50, 0.72, 0.73, 0.75, 1.00, 1.50):
    hits = []
    near = []
    for n in range(256):
        vt = amp * hv_mag * math.sin(2.0 * math.pi * 187.5 * n / SR + hv_ang)
        v0 = vt * ws187[0]
        r_tot = abs(vt) / v_lim
        r_0 = abs(v0) / v_lim
        if r_tot > 0.95 and r_0 < 1.05:
            near.append((n, r_0, r_tot))
        if r_tot > 1.0 and r_0 < 1.0:
            hits.append((n, r_0, r_tot))
    print(f"amp={amp:4.2f}: hits(|v0|<1<|vt|)={len(hits)} {[(n, round(r0,4), round(rt,4)) for n,r0,rt in hits[:4]]}")
    if not hits:
        print(f"          near(0.95..1.05): {[(n, round(r0,4), round(rt,4)) for n,r0,rt in near[:4]]}")

print("\n=== CHECK 2: Oracle 187.5 Hz phi=0..175 deg at amp=0.65 & amp=1.50 (IgnLo=1, FRel=20ms) ===")
def run_vel(x0, extra=None, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048601, 0.0)]
    if extra: ovs.extend(extra)
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def run_unlim(x0, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

for amp in (0.65, 1.50):
    print(f"\n--- 187.5 Hz amp={amp} phase sweep (IgnLo=1, FRel=20ms) ---")
    for deg in range(0, 180, 15):
        ph = math.radians(deg)
        x0 = [amp * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_unlim(x0)
        yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0)])
        g12 = proj_amp(yv, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        # Also compute exact discrete hits in 0..255
        hits = [(n, abs(amp*hv_mag*math.sin(2*math.pi*187.5*n/SR + ph + hv_ang))/v_lim)
                for n in range(256)
                if 1.0 < abs(amp*hv_mag*math.sin(2*math.pi*187.5*n/SR + ph + hv_ang))/v_lim < 1.0/ws187[0]]
        print(f"  phi={deg:3d} deg: oracle_b12={g12:.5f}  n_hits(|v0|<1<|vt|)={len(hits)}  hits={[(n, round(r,4)) for n,r in hits[:3]]}")

print("\n=== CHECK 3: 150Hz (pure B0) + 600Hz (pure B2) with a2=0.03 (v2/vlim = 1.226!), IgnLo=1 vs 0 ===")
for ign_lo in (0, 1):
    print(f"\n--- 150+600Hz a2=0.03 (v2=1.226*vlim) IgnLo={ign_lo} FRel=200ms ---")
    for a0 in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00):
        x0 = [a0*math.sin(2*math.pi*150.0*n/SR) + 0.03*math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
        yu = run_unlim(x0)
        yv = run_vel(x0, [("LSM", 1048577, 200.0), ("LSM", P0+23, float(ign_lo))])
        g0 = proj_amp(yv, 150.0, 12*256, 320) / proj_amp(yu, 150.0, 12*256, 320) if a0 > 0 else 1.0
        g2 = proj_amp(yv, 600.0, 12*256, 320) / proj_amp(yu, 600.0, 12*256, 320)
        print(f"  a0={a0:4.2f} (v0/vlim={a0*6.065:5.2f}): g0={g0:.5f}, g2={g2:.5f}")
