import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
N = 8192
P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(params)
cfg = st.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale
d_lim = cfg.displacement_limit

# Build our current H_v and H_x from bank 12, AND also check bank 6 and bank 15!
def build_hv_hx(base_id):
    vals = {pid: float(p.get("val", p.get("cur"))) for pid, p in params.items()}
    rdc = vals[base_id + 1]
    bl  = vals[base_id + 4]
    mms = vals[base_id + 5] * 1e-3
    rms = vals[base_id + 6]
    kms = vals[base_id + 7]
    en_lr2 = vals.get(base_id + 13, 0.0) > 0.5
    rle2 = vals.get(base_id + 15, 0.0)
    le = vals.get(base_id + 16, 0.0)
    le2 = vals.get(base_id + 17, 0.0)
    print(f"Bank {base_id//1024:2d}: Rdc={rdc:.4f} Bl={bl:.4f} Mms={mms*1e3:.4f}g Rms={rms:.4f} Kms={kms:.1f} f0={math.sqrt(kms/mms)/(2*math.pi):.2f}Hz en_lr2={en_lr2} Le={le:.6f} Le2={le2:.6f} RLe2={rle2:.4f}")
    g0 = bl / (rdc * mms)
    d1 = (rms + bl*bl/rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * SR
    a0 = K*K + d1*K + w0_sq
    bv0 = g0 * K / a0
    bx0 = g0 / a0
    a1 = 2.0 * (w0_sq - K*K) / a0
    a2 = (K*K - d1*K + w0_sq) / a0
    def hv(f, use_lr2=False):
        if not use_lr2:
            z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
            zm1 = 1.0 / z
            return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1 * zm1 + a2 * zm1 * zm1)) * vfs
        else:
            s = complex(0.0, 2.0 * math.pi * f)
            zm = mms*s*s + rms*s + kms
            ze = rdc
            if en_lr2 and le2 > 0 and rle2 > 0:
                ze = rdc + s*le + (s*le2*rle2)/(s*le2 + rle2)
            # H_v(s) = Bl*s / (ze*zm + Bl^2*s)
            return abs(bl * s / (ze * zm + bl*bl*s)) * vfs
    def hx(f):
        z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
        zm1 = 1.0 / z
        return abs(bx0 * (1 + 2*zm1 + zm1*zm1) / (1.0 + a1 * zm1 + a2 * zm1 * zm1)) * vfs
    return hv, hx

hv12, hx12 = build_hv_hx(12288 + int(round(params[2052]["val"])) * 1024)
hv15, hx15 = build_hv_hx(15360 + int(round(params[2052]["val"])) * 1024)
hv6,  hx6  = build_hv_hx(6144  + int(round(params[21504]["val"])) * 1024)

# Also comp biquad response
def comp_resp(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    num = cfg.comp_b0 + cfg.comp_b1 * zm1 + cfg.comp_b2 * zm1 * zm1
    den = 1.0 + cfg.comp_a1 * zm1 + cfg.comp_a2 * zm1 * zm1
    return abs(num / den)

def fade_in(n, L=2048):
    return 1.0 if n >= L else 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

print("\n=== MEASURE EXACT |H_v_oracle(f)| AT PURE BAND CENTERS (150, 450, 600, 900, 1950, 3000, 4500 Hz) ===")
# Pick exact multiples of 150 Hz so EACH tone is 100% inside ONE band (except 450=k3=B1, 600=k4=B2, 900=k6=B3, 1950=k13=B4, 150=k1=B0)!
freqs = [150.0, 300.0, 450.0, 600.0, 900.0, 1950.0, 3000.0, 4500.0]
for cr in (0, 1):
    print(f"\n--- CR = {cr} (IgnLo=0, IgnHi=0, MaxVelAtten=30dB, FRel=200ms) ---")
    for f in freqs:
        # Target v ~ 2.0 * v_lim
        hv_est = hv12(f) * (comp_resp(f) if cr else 1.0)
        amp = min(0.8, 2.0 * v_lim / max(hv_est, 1e-6))
        x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yv = run_lsm(x, [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                         ("LSM", P0+23, 0.0), ("LSM", P0+24, 0.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 200.0)])
        # Measure RMS ratio over steady state b24..b28 (exact integer cycles of 150Hz: 1280 = 4*320!)
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
        rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 24*256+1280)))
        g = rv / ru
        # Effective |H_v_oracle| * vfs = v_lim / (g * amp) (ignoring 0.99 or soft-knee factor)
        hv_or_raw = v_lim / (g * amp)
        hv_12_val = hv12(f) * (comp_resp(f) if cr else 1.0)
        hv_6_lr2  = hv6(f, use_lr2=True) * (comp_resp(f) if cr else 1.0)
        hv_12_lr2 = hv12(f, use_lr2=True) * (comp_resp(f) if cr else 1.0)
        print(f"  f={f:6.1f}: g={g:.5f}  Hv_or={hv_or_raw:.5f} | or/hv12={hv_or_raw/hv_12_val:.5f}  or/hv12_lr2={hv_or_raw/hv_12_lr2:.5f}  or/hv6_lr2={hv_or_raw/hv_6_lr2:.5f}")

print("\n=== MEASURE EXACT |H_x_oracle(f)| (DispOnly, CR=0 & CR=1) ===")
for cr in (0, 1):
    print(f"\n--- DispOnly CR = {cr} ---")
    for f in (75.0, 150.0, 300.0, 450.0, 600.0):
        hx_est = hx12(f) * (comp_resp(f) if cr else 1.0)
        amp = min(1.5, 1.5 * d_lim / max(hx_est, 1e-9))
        x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yd = run_lsm(x, [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 24*256+1280)))
        rd = math.sqrt(sum(yd[i]**2 for i in range(24*256, 24*256+1280)))
        g = rd / ru
        hx_or = d_lim / (g * amp)
        print(f"  f={f:6.1f}: g={g:.5f}  Hx_or={hx_or:.7f} | or/hx12={hx_or/hx_est:.5f}")
