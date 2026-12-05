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
        ("LSM", 1048580, 0.0),  # ControlSamplePeak=0
        ("LSM", 1048581, 0.0),  # ControlDisplacement=0
        ("LSM", 1048582, 1.0),  # ControlVelocity=1
        ("LSM", 1048584, 0.0),  # ControlTemperature=0
    ]
    if extra_ovs:
        ovs_on.extend(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=bs, overrides=ovs_off), 4)[0]
    yv = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=bs, overrides=ovs_on), 4)[0]
    return yu, yv

# =====================================================================
# EXP 1: Measure ALL 5 band gains (g0..g4) on 400 Hz across MaxAtt=6,11,14 dB
# Use TWO-RUN DIFFERENCE (with and without tiny probe tones) so ANY modulation
# sideband of the 400 Hz carrier cancels out COMPLETELY!!
# Wait: probe_amp = 1e-3 is small enough not to perturb 400 Hz, and subtracting
# yv_base (without probes) from yv_probe (with probes) gives EXACT linear gain g0..g4!
# =====================================================================
print("=== EXP 1: EXACT 5 BAND GAINS (differential probe) on 400 Hz across MaxAtt=6,11,14 ===")
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
hv400 = hv_steady(400.0)
probe_amp = 1e-3

for max_att in (6.0, 11.0, 14.0):
    gmin = 10.0**(-max_att/20.0)
    print(f"\n--- MaxVelocityAttenuation = {max_att:.1f} dB (g_min = {gmin:.5f}) ---")
    for amp in (0.12, 0.20, 0.24, 0.28, 0.32, 0.36, 0.44, 0.60, 0.80):
        x_base = [fade_in(n) * amp * math.sin(2*math.pi*400.0*n/SR) for n in range(N)]
        x_prb = [
            x_base[n] + fade_in(n) * probe_amp * (
                math.sin(2*math.pi*150.0*n/SR)
                + math.sin(2*math.pi*600.0*n/SR)
                + math.sin(2*math.pi*1500.0*n/SR)
                + math.sin(2*math.pi*4500.0*n/SR)
            )
            for n in range(N)
        ]
        ovs = [("LSM", P0 + 22, max_att), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0)]
        yu0, yv0 = run_vel(x_base, extra_ovs=ovs)
        yu1, yv1 = run_vel(x_prb, extra_ovs=ovs)
        du = [yu1[i] - yu0[i] for i in range(N)]
        dv = [yv1[i] - yv0[i] for i in range(N)]
        i0, i1 = 6400, 6400 + 960
        g0 = dft_tone(dv, 150.0, i0, i1) / dft_tone(du, 150.0, i0, i1)
        g2 = dft_tone(dv, 600.0, i0, i1) / dft_tone(du, 600.0, i0, i1)
        g3 = dft_tone(dv, 1500.0, i0, i1) / dft_tone(du, 1500.0, i0, i1)
        g4 = dft_tone(dv, 4500.0, i0, i1) / dft_tone(du, 4500.0, i0, i1)
        g400 = dft_tone(yv0, 400.0, i0, i1) / dft_tone(yu0, 400.0, i0, i1)
        # Also measure per-block RMS ratio across 4 blocks to see if gain is constant or oscillating
        blks = [math.sqrt(sum(yv0[k]**2 for k in range(b*256, (b+1)*256)) / max(sum(yu0[k]**2 for k in range(b*256, (b+1)*256)), 1e-12)) for b in range(25, 29)]
        g1 = (g400 + 0.12423 * g2) / 1.12423
        v_rat = amp * hv400 / v_lim
        v_res = v_rat * gmin
        osc = max(blks) - min(blks)
        print(f"  amp={amp:4.2f} v/vl={v_rat:5.2f} gm*v/vl={v_res:4.2f} | g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f} g400={g400:.4f} osc={osc:.4f}")

# =====================================================================
# EXP 2: Direct 2-phase test of water-fill starting from g_rel[b]!
# =====================================================================
print("\n=== EXP 2: 2-phase water-fill from g_rel[b] (150 Hz pre-cut -> 150+600 Hz) ===")
N3 = 8192
hv150 = hv_steady(150.0)
hv600 = hv_steady(600.0)
a150_p1 = 2.0 * v_lim / hv150
a150_p2 = 1.0 * v_lim / hv150
a600_p2 = 1.0 * v_lim / hv600
for low_rel_ms in (50.0, 100.0, 500.0, 1000.0):
    x = []
    for n in range(N3):
        if n < 3072:
            env = min(1.0, n / 512.0)
            s = env * a150_p1 * math.sin(2*math.pi*150.0*n/SR) + 1e-3 * math.sin(2*math.pi*600.0*n/SR)
        elif n < 3584:
            s = 1e-3 * math.sin(2*math.pi*150.0*n/SR) + 1e-3 * math.sin(2*math.pi*600.0*n/SR)
        else:
            s = a150_p2 * math.sin(2*math.pi*150.0*n/SR) + a600_p2 * math.sin(2*math.pi*600.0*n/SR)
        x.append(s)
    yu, yv = run_vel(x, extra_ovs=[
        ("LSM", P0 + 22, 30.0),          # MaxVelocityAttenuation = 30 dB
        ("LSM", P0 + 23, 0.0),           # VelocityIgnoreLowBand = 0
        ("LSM", 1048577, 100.0),         # FastReleaseTime = 100 ms
        ("LSM", 1048594, low_rel_ms),    # LowBandReleaseTime
    ])
    print(f"\n--- LowBandReleaseTime = {low_rel_ms} ms (FastRel=100ms, IgnLo=0) ---")
    for blk in (11, 13, 14, 15, 16, 17, 18, 20, 24, 28):
        i0 = blk * 256; i1 = i0 + 320
        if i1 > N3: break
        g0 = dft_tone(yv, 150.0, i0, i1) / max(dft_tone(yu, 150.0, i0, i1), 1e-12)
        g2 = dft_tone(yv, 600.0, i0, i1) / max(dft_tone(yu, 600.0, i0, i1), 1e-12)
        print(f"  blk={blk:2d}: g0={g0:.5f}  g2={g2:.5f}  g0+g2={g0+g2:.5f}")
