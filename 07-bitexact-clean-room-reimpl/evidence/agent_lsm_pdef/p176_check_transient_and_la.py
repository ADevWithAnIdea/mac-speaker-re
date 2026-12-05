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
g0_ts = bl / (rdc * mms)
d1 = (rms + bl*bl/rdc) / mms
w0_sq = kms / mms
K = 2.0 * SR
a0 = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0
a1 = 2.0 * (w0_sq - K*K) / a0
a2 = (K*K - d1*K + w0_sq) / a0

def hv_filter_zero_init(u_seq):
    z1 = z2 = 0.0
    out = []
    for u in u_seq:
        vv = u * vfs
        y = bv0 * vv + z1
        z1 = -a1 * y + z2
        z2 = -bv0 * vv - a2 * y
        out.append(y)
    return out

# Check peak of zero-init H_v on pure 187.5 Hz sine (amplitude 1.0) vs phase phi!
print("=== TEST A: Zero-init H_v(z) peak on 187.5Hz unit sine over window [pre..pre+256] ===")
# At 187.5Hz: W1=0.03976, W2=0.02698.
for pre in (0, 32, 64, 160):
    peaks = []
    for deg in (0, 30, 60, 90, 120, 150):
        ph = math.radians(deg)
        u = [math.sin(2*math.pi*187.5*i/SR + ph) for i in range(pre + 288)]
        v = hv_filter_zero_init(u)
        pk = max(abs(x) for x in v[pre:pre+288])
        # Compute predicted g1 = v_lim / (1.50 * W1 * pk)
        v1_15 = 1.50 * 0.03976 * pk
        peaks.append(f"{deg}:pk={pk:.3f}(v1@1.5={v1_15/v_lim:.3f})")
    print(f"pre={pre:3d}: " + " ".join(peaks))

print("\n=== TEST B: What does LA=128 do on 187.5Hz@0.65 (check g0,g1,g2,g3 & latency!) ===")
def run_vel(x0, extra=None, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048601, 0.0)]
    if extra: ovs.extend(extra)
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def run_unlim(x0, extra=None, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    if extra: ovs.extend(extra)
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

# Check impulse latency vs LA!
imp = [0.0] * 2048
imp[512] = 0.01
for la_samp in (0, 32, 64, 96, 128):
    la_ms = la_samp * 1000.0 / SR
    yu = run_unlim(imp, [("LSM", 1048592, la_ms)])
    pk_i = max(range(len(yu)), key=lambda i: abs(yu[i]))
    print(f"LA={la_samp:3d} samp: unlim impulse delay = {pk_i - 512} samples")

# Check g0, g1, g2, g3 at LA=128 on 187.5Hz@0.65
eps = 1e-4
x0 = [0.65*math.sin(2*math.pi*187.5*n/SR) + eps*math.sin(2*math.pi*150.0*n/SR)
      + eps*math.sin(2*math.pi*450.0*n/SR) + eps*math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
for la_samp in (32, 64, 128):
    la_ms = la_samp * 1000.0 / SR
    yu = run_unlim(x0, [("LSM", 1048592, la_ms)])
    yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0), ("LSM", 1048592, la_ms)])
    s0 = 10 * 256
    g187 = proj_amp(yv, 187.5, s0, 1280) / proj_amp(yu, 187.5, s0, 1280)
    g0p = proj_amp(yv, 150.0, s0, 1280) / proj_amp(yu, 150.0, s0, 1280)
    g1p = proj_amp(yv, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
    g2p = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
    print(f"LA={la_samp:3d}: g187={g187:.5f} | g0(150)={g0p:.5f} g1(450)={g1p:.5f} g2(600)={g2p:.5f}")

print("\n=== TEST C: Check PeakOnly on 187.5 Hz amp=1.50 vs phase! (Does PeakOnly depend on phase?) ===")
for deg in (0, 30, 60, 90, 120, 150):
    ph = math.radians(deg)
    x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
    yu = run_unlim(x0)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048577, 20.0)]
    yp = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    g12 = proj_amp(yp, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
    print(f"PeakOnly 187.5@1.50 phi={deg:3d}: g12={g12:.6f}")

print("\n=== TEST D: Check VelOnly on 187.5 Hz amp=1.50 vs AttackTime (160 vs 80 vs 320 samp)! ===")
for atk_samp in (80, 160, 320):
    atk_ms = atk_samp * 1000.0 / SR
    row = []
    for deg in (0, 30, 90):
        ph = math.radians(deg)
        x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_unlim(x0, [("LSM", 1048593, atk_ms)])
        yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0), ("LSM", 1048593, atk_ms)])
        g12 = proj_amp(yv, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        row.append(f"{deg}:{g12:.5f}")
    print(f"Attack={atk_samp:3d} samp: " + "  ".join(row))
