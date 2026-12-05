import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(params)
cfg = st.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0 = bl / (rdc * mms)
d1 = (rms + bl*bl/rdc) / mms
w0_sq = kms / mms
K = 2.0 * SR
a0 = K*K + d1*K + w0_sq
bv0 = g0 * K / a0
bx0 = g0 / a0
a1 = 2.0 * (w0_sq - K*K) / a0
a2 = (K*K - d1*K + w0_sq) / a0

def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1 * zm1 + a2 * zm1 * zm1)) * vfs

def hv_zero_init_ratio(f, pre, win=256, phi=0.0):
    z1 = z2 = 0.0
    pk = 0.0
    for i in range(pre + win):
        vv = math.sin(2*math.pi*f*i/SR + phi) * vfs
        y = bv0 * vv + z1
        z1 = -a1 * y + z2
        z2 = -bv0 * vv - a2 * y
        if i >= pre and abs(y) > pk:
            pk = abs(y)
    return pk / hv_steady(f)

freqs = [150.0, 300.0, 450.0, 600.0, 900.0, 1950.0, 3000.0, 4500.0]
or_ratios = [1.14938, 1.03676, 1.02774, 1.05374, 1.09532, 1.09165, 1.09140, 1.08587]

print("=== CHECK 1: Zero-init H_v overshoot ratio vs Oracle or/hv12 ===")
print("Oracle or/hv12: ", " ".join(f"{f:4.0f}:{r:.4f}" for f, r in zip(freqs, or_ratios)))
for pre in (0, 32, 64, 96, 128, 160):
    # Max over 16 phases
    rs = []
    for f in freqs:
        r_max = max(hv_zero_init_ratio(f, pre, 256, phi=k*math.pi/16) for k in range(16))
        rs.append(r_max / 0.99)
    print(f"pre={pre:3d} (max/0.99):", " ".join(f"{f:4.0f}:{r:.4f}" for f, r in zip(freqs, rs)))

print("\n=== CHECK 2: WAIT! Check Oracle on 150, 450, 600, 900, 1950 Hz WITH VARYING Rms/Kms/Mms OR check phase dependence of 600Hz/900Hz/1950Hz! ===")
# Check if 150Hz, 600Hz, 900Hz, 1950Hz depend on phase phi OR on FastReleaseTime=10000ms!
N = 8192
P0 = 1034 * 1024
def fade_in(n, L=2048):
    return 1.0 if n >= L else 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

for f in (150.0, 450.0, 600.0, 900.0, 1950.0):
    amp = min(0.8, 2.0 * v_lim / hv_steady(f))
    gs = []
    for deg in (0, 45, 90):
        ph = math.radians(deg)
        x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR + ph) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                         ("LSM", P0+23, 0.0), ("LSM", P0+24, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)])
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
        rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 24*256+1280)))
        gs.append(f"{deg}:{rv/ru:.5f}")
    # Also check LA=0 vs LA=32 vs LA=96 at phi=0!
    las = []
    for la_samp in (0, 32, 96):
        x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048592, la_samp*1000.0/SR)])
        yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                         ("LSM", P0+23, 0.0), ("LSM", P0+24, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0), ("LSM", 1048592, la_samp*1000.0/SR)])
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
        rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 24*256+1280)))
        las.append(f"LA{la_samp}:{rv/ru:.5f}")
    print(f"f={f:6.1f}: " + " ".join(gs) + "  |  " + " ".join(las))
