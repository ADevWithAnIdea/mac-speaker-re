import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim0 = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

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
# TEST 1: Pin EXACT overflow threshold on pure 600 Hz (fine sweep of gm*v/vl)
# across VelocityLimit0 = 0.04558 vs 0.09116 and MaxAtt = 6 vs 11 dB!
# =====================================================================
print("=== TEST 1: Fine sweep of 600 Hz overflow threshold vs v_lim and MaxAtt ===")
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
hv600 = hv_steady(600.0)

for (vl_mult, max_att) in [(1.0, 11.0), (2.0, 11.0), (1.0, 6.0)]:
    vl = v_lim0 * vl_mult
    gmin = 10.0**(-max_att/20.0)
    print(f"\n--- v_lim = {vl:.5f} ({vl_mult}x), MaxAtt = {max_att} dB (gmin={gmin:.5f}) ---")
    for target_gm_vr in (1.5, 1.8, 1.95, 2.00, 2.05, 2.10, 2.20, 2.40, 2.60, 3.00):
        amp = target_gm_vr * vl / (gmin * hv600)
        x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
        x_prb = [
            x_base[n] + fade_in(n) * 1e-3 * (
                math.sin(2*math.pi*150.0*n/SR)
                + math.sin(2*math.pi*450.0*n/SR)
                + math.sin(2*math.pi*900.0*n/SR)
                + math.sin(2*math.pi*4500.0*n/SR)
            ) for n in range(N)
        ]
        ovs = [
            ("LSM", P0 + 9, vl),         # VelocityLimit0
            ("LSM", P0 + 10, vl * 2.0),  # VelocityLimit1
            ("LSM", P0 + 11, vl * 4.0),  # VelocityLimit2
            ("LSM", P0 + 22, max_att),
            ("LSM", P0 + 23, 0.0),
            ("LSM", P0 + 24, 0.0),
            ("LSM", 1048577, 1000.0),
            ("LSM", 1048594, 1000.0),
        ]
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
        print(f"  gm*v/vl={target_gm_vr:4.2f} (amp={amp:.4f}) | g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f}")

# =====================================================================
# TEST 2: Does overflow cut g0/g4 when VelocityIgnoreLowBand=1 / HighBand=1?
# And what happens to 400 Hz (no probes!) with IgnLo=1 vs IgnLo=0?
# =====================================================================
print("\n=== TEST 2: Pure 400 Hz (NO probes) with MaxAtt=11 dB, IgnLo=0 vs IgnLo=1 ===")
hv400 = hv_steady(400.0)
for ign_lo in (0.0, 1.0):
    print(f"\n--- VelocityIgnoreLowBand = {int(ign_lo)} ---")
    for target_gm_vr in (1.0, 1.4, 1.6, 1.8, 1.95, 2.05, 2.15, 2.25, 2.50, 3.00):
        amp = target_gm_vr * v_lim0 / (0.28184 * hv400)
        x = [fade_in(n) * amp * math.sin(2*math.pi*400.0*n/SR) for n in range(N)]
        ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, ign_lo), ("LSM", P0 + 24, 1.0),
               ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
        yu, yv = run_vel(x, extra_ovs=ovs)
        i0, i1 = 6400, 6400 + 960
        g400 = dft_tone(yv, 400.0, i0, i1) / dft_tone(yu, 400.0, i0, i1)
        print(f"  gm*v/vl={target_gm_vr:4.2f} | g400={g400:.5f}")

# =====================================================================
# TEST 3: Clean solver law WITH vs WITHOUT Phase 1 pre-cut (smooth 2048-sample fade!)
# =====================================================================
print("\n=== TEST 3: 150 + 600 Hz WITH vs WITHOUT pre-cut (Rel=2000ms, smooth 2048 fade) ===")
hv150 = hv_steady(150.0)
N3 = 10240
for (v0_r, v2_r) in [(1.0, 0.5), (1.0, 1.0), (2.0, 0.5), (0.5, 2.0), (1.5, 1.5), (2.0, 1.5)]:
    a150_p1 = 2.5 * v_lim0 / hv150
    a150_p2 = v0_r * v_lim0 / hv150
    a600_p2 = v2_r * v_lim0 / hv600
    res = {}
    for precut in (False, True):
        x = []
        for n in range(N3):
            if precut and n < 2560:
                e = min(1.0, n / 512.0) * min(1.0, (2560 - n) / 256.0)
                s = e * a150_p1 * math.sin(2*math.pi*150.0*n/SR)
            elif n < 3072:
                s = 0.0
            else:
                m = n - 3072
                e = 1.0 if m >= 2048 else 0.5 * (1.0 - math.cos(math.pi * m / 2048.0))
                s = e * (a150_p2 * math.sin(2*math.pi*150.0*n/SR) + a600_p2 * math.sin(2*math.pi*600.0*n/SR))
            x.append(s)
        ovs = [("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0),
               ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0)]
        yu, yv = run_vel(x, extra_ovs=ovs)
        i0, i1 = 7680, 7680 + 960
        g0 = dft_tone(yv, 150.0, i0, i1) / dft_tone(yu, 150.0, i0, i1)
        g2 = dft_tone(yv, 600.0, i0, i1) / dft_tone(yu, 600.0, i0, i1)
        res[precut] = (g0, g2)
    g0a, g2a = res[False]
    g0b, g2b = res[True]
    print(f"  (v0={v0_r:.1f}, v2={v2_r:.1f}) | NO-precut: ({g0a:.4f}, {g2a:.4f}) c=({g0a*v0_r:.3f},{g2a*v2_r:.3f}) | PRECUT(g0~0.41): ({g0b:.4f}, {g2b:.4f}) c=({g0b*v0_r:.3f},{g2b*v2_r:.3f})")
