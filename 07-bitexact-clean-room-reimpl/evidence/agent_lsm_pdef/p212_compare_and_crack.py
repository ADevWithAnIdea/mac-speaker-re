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

def run_both(x, extra_ovs=None, bs=256):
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
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=bs, overrides=ovs_on), 4)[0]
    # Also run ours with same overrides!
    p_mod = {k: dict(v) for k, v in params.items()}
    for _, pid, val in ovs_on:
        if pid in p_mod:
            p_mod[pid]["val"] = val
    st = Stage10bLSMPdef.from_lsm_params(p_mod)
    ym = oracle.deinterleave(st.process_interleaved(inp, in_ch=4, block_size=bs), 4)[0]
    return yu, yo, ym

print("hv_steady:", {f: round(hv_steady(f), 4) for f in (150, 400, 450, 600, 900, 1950)})

# =====================================================================
# 1. Compare Oracle vs Ours on EXP A2 (150+600 Hz at 4 phases)
# =====================================================================
print("\n=== 1. Oracle vs Ours on 150+600 Hz at 4 phases (Rel=2000ms, MaxAtt=30) ===")
N = 9600
def fade_in(n, L=1920): return 1.0 if n >= L else 0.5*(1.0 - math.cos(math.pi*n/L))
ai = 1.5 * v_lim / hv_steady(150.0); aj = 1.5 * v_lim / hv_steady(600.0)
ovs_a = [("LSM", P0 + 22, 30.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
         ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0)]
for ph in (0.0, math.pi/4, math.pi/2, math.pi):
    x = [fade_in(n) * (ai * math.sin(2*math.pi*150*n/SR) + aj * math.sin(2*math.pi*600*n/SR + ph)) for n in range(N)]
    yu, yo, ym = run_both(x, extra_ovs=ovs_a)
    i0, i1 = 6400, 6400 + 960
    go0 = dft_tone(yo, 150.0, i0, i1) / dft_tone(yu, 150.0, i0, i1)
    go2 = dft_tone(yo, 600.0, i0, i1) / dft_tone(yu, 600.0, i0, i1)
    gm0 = dft_tone(ym, 150.0, i0, i1) / dft_tone(yu, 150.0, i0, i1)
    gm2 = dft_tone(ym, 600.0, i0, i1) / dft_tone(yu, 600.0, i0, i1)
    print(f"  ph={ph:.2f}: ORACLE=({go0:.4f}, {go2:.4f})  OURS=({gm0:.4f}, {gm2:.4f})")

# =====================================================================
# 2. Check 600 Hz (gm*v/vl = 2.10, 2.60) vs probe_amp AND 900 Hz up to gm*v/vl = 8.0!
# =====================================================================
print("\n=== 2. 600 Hz gm*v/vl = 2.10 vs probe_amp (MaxAtt=11 dB, Rel=1000ms) ===")
hv600 = hv_steady(600.0)
amp = 2.10 * v_lim / (0.28184 * hv600)
x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
ovs_11 = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0),
          ("LSM", 1048577, 1000.0), ("LSM", 1048594, 1000.0)]
yu0, yo0, _ = run_both(x_base, extra_ovs=ovs_11)
for pa in (1e-5, 1e-4, 1e-3, 5e-3):
    x_p = [x_base[n] + fade_in(n) * pa * (math.sin(2*math.pi*150*n/SR) + math.sin(2*math.pi*450*n/SR) + math.sin(2*math.pi*900*n/SR)) for n in range(N)]
    yu1, yo1, _ = run_both(x_p, extra_ovs=ovs_11)
    du = [yu1[i] - yu0[i] for i in range(N)]
    do = [yo1[i] - yo0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g0 = dft_tone(do, 150.0, i0, i1) / dft_tone(du, 150.0, i0, i1)
    g1 = dft_tone(do, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g3 = dft_tone(do, 900.0, i0, i1) / dft_tone(du, 900.0, i0, i1)
    print(f"  probe_amp={pa:.0e}: g0={g0:.4f} g1={g1:.4f} g3={g3:.4f}")

print("\n=== 3. 900 Hz overflow up to gm*v/vl = 10.0! ===")
hv900 = hv_steady(900.0)
for gm_vr in (3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
    amp = gm_vr * v_lim / (0.28184 * hv900)
    x_base = [fade_in(n) * amp * math.sin(2*math.pi*900.0*n/SR) for n in range(N)]
    x_p = [x_base[n] + fade_in(n) * 1e-3 * (math.sin(2*math.pi*150*n/SR) + math.sin(2*math.pi*450*n/SR) + math.sin(2*math.pi*600*n/SR) + math.sin(2*math.pi*4500*n/SR)) for n in range(N)]
    yu0, yo0, _ = run_both(x_base, extra_ovs=ovs_11)
    yu1, yo1, _ = run_both(x_p, extra_ovs=ovs_11)
    du = [yu1[i] - yu0[i] for i in range(N)]
    do = [yo1[i] - yo0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g0 = dft_tone(do, 150.0, i0, i1) / dft_tone(du, 150.0, i0, i1)
    g1 = dft_tone(do, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g2 = dft_tone(do, 600.0, i0, i1) / dft_tone(du, 600.0, i0, i1)
    g3 = dft_tone(yo0, 900.0, i0, i1) / dft_tone(yu0, 900.0, i0, i1)
    g4 = dft_tone(do, 4500.0, i0, i1) / dft_tone(du, 4500.0, i0, i1)
    print(f"  gm*v/vl={gm_vr:4.1f} (amp={amp:.3f}): g0={g0:.4f} g1={g1:.4f} g2={g2:.4f} g3={g3:.4f} g4={g4:.4f}")

# =====================================================================
# 4. Also test 450 Hz and 600 Hz with VelocityReleaseTime=500ms vs 50ms vs 2000ms
# AND with FastReleaseTime=200ms vs 1000ms!
# =====================================================================
print("\n=== 4. Does g1=0.5653 on 600 Hz (gm*v/vl=2.10) depend on FastRel, VelRel, or AttackTime? ===")
amp = 2.10 * v_lim / (0.28184 * hv600)
x_base = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
x_p = [x_base[n] + fade_in(n) * 1e-3 * math.sin(2*math.pi*450*n/SR) for n in range(N)]
for label, ov_extra in [
    ("stock FastRel=200", [("LSM", 1048577, 200.0)]),
    ("FastRel=1000", [("LSM", 1048577, 1000.0)]),
    ("VelRel=50", [("LSM", 1048577, 1000.0), ("LSM", 1048600, 50.0)]),
    ("VelRel=2000", [("LSM", 1048577, 1000.0), ("LSM", 1048600, 2000.0)]),
    ("MaxAtt=20dB (same amp)", [("LSM", P0 + 22, 20.0), ("LSM", 1048577, 1000.0)]),
]:
    ovs = [("LSM", P0 + 22, 11.0), ("LSM", P0 + 23, 0.0), ("LSM", P0 + 24, 0.0)] + ov_extra
    yu0, yo0, _ = run_both(x_base, extra_ovs=ovs)
    yu1, yo1, _ = run_both(x_p, extra_ovs=ovs)
    du = [yu1[i] - yu0[i] for i in range(N)]
    do = [yo1[i] - yo0[i] for i in range(N)]
    i0, i1 = 6400, 6400 + 960
    g1 = dft_tone(do, 450.0, i0, i1) / dft_tone(du, 450.0, i0, i1)
    g2 = dft_tone(yo0, 600.0, i0, i1) / dft_tone(yu0, 600.0, i0, i1)
    print(f"  {label:24s}: g1={g1:.4f} g2={g2:.4f}")
