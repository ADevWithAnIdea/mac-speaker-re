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

# Build exact 320-tap h_band & H_v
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

def compute_v_win_for_steady_sine(freq, amp, deg):
    # Steady state u_win[b][0..447] at block b=12 (t_out = 12*256 + i, t_in = t_out - 352)
    ph = math.radians(deg)
    ws = [sum(h_band[b][idx] * math.cos(2.0*math.pi*freq*lag/SR) for idx, lag in enumerate(range(-159, 161))) for b in range(5)]
    v_win = []
    for b in range(5):
        z1 = z2 = 0.0
        vb = []
        for i in range(448):
            t_in = 12*256 - 352 + i
            u = amp * ws[b] * math.sin(2.0*math.pi*freq*t_in/SR + ph)
            vv = u * vfs
            y = bv0 * vv + z1
            z1 = -a1_c * y + z2
            z2 = -bv0 * vv - a2_c * y
            if i >= 160:
                vb.append(y / v_lim)
        v_win.append(vb)
    return v_win  # 5 x 288

print("=== 1. Inspect v_win[0..4] on 187.5 Hz amp=0.65 across CUT vs NO-CUT phases ===")
# Known from p175: CUT={0, 5, 80, 85, 150, 155, 160, 165, 170, 175}, NO-CUT={10..75, 90..145}
for deg in (0, 5, 10, 30, 75, 80, 85, 90, 145, 150, 165, 175):
    vw = compute_v_win_for_steady_sine(187.5, 0.65, deg)
    # Find worst sample i of |sum vw|
    best_i = max(range(288), key=lambda i: abs(sum(vw[b][i] for b in range(5))))
    s_tot = sum(vw[b][best_i] for b in range(5))
    # Also check peak of |v0| and peak of |v1+v2| and check i=0..31!
    s0 = sum(vw[b][0] for b in range(5))
    # Check count of samples where |v0| < 1 < |v_tot| in [0..287] and in [0..31]
    hits_all = [(i, round(vw[0][i],3), round(sum(vw[b][i] for b in range(5)),3)) for i in range(288)
                if abs(vw[0][i]) < 1.0 and abs(sum(vw[b][i] for b in range(5))) > 1.0]
    # Also check max(|v0|) and where it occurs, and check signs of v0 vs v1+v2!
    # Check if there is ANY sample where v0 and v1+v2 have OPPOSITE sign or where |v_tot| > 1 and |v0| < 0.95!
    max_v12 = max(abs(vw[1][i]+vw[2][i]) for i in range(288))
    tag = "CUT  " if deg in (0, 5, 80, 85, 150, 155, 160, 165, 170, 175) else "NOCUT"
    print(f"phi={deg:3d} [{tag}]: best_i={best_i:3d} tot={s_tot:+.3f} v0={vw[0][best_i]:+.3f} v1={vw[1][best_i]:+.3f} v2={vw[2][best_i]:+.3f} | v(i=0)={s0:+.3f} | hits(|v0|<1<|vt|)={len(hits_all)}")

print("\n=== 2. Compare 187.5 Hz phi=0 amp=0.72 (CUT) vs 0.73 (NOCUT) ===")
for amp in (0.72, 0.73):
    vw = compute_v_win_for_steady_sine(187.5, amp, 0)
    best_i = max(range(288), key=lambda i: abs(sum(vw[b][i] for b in range(5))))
    # Also check samples near |v_tot| = 1.0!
    near1 = [(i, round(vw[0][i],4), round(sum(vw[b][i] for b in range(5)),4)) for i in range(288)
             if 0.92 <= abs(sum(vw[b][i] for b in range(5))) <= 1.12]
    print(f"amp={amp:.2f}: best_i={best_i} tot={sum(vw[b][best_i] for b in range(5)):+.4f} v0={vw[0][best_i]:+.4f} v1={vw[1][best_i]:+.4f}")
    print(f"  near1 ({len(near1)}): {near1[:8]}")

print("\n=== 3. WAIT A SECOND! Check block-by-block v0 vs v_tot on 150+600Hz (IgnLo=1, v2=1.2) at v0=2.8 vs 2.9! ===")
# Check with pure steady sine (no fade-in, start=0, FRel=20ms) for v0 = 2.0, 2.1, 2.2, 2.3, 2.4, 2.5!
N = 4096
def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

a2 = 1.2 * v_lim / hv_steady(600.0)
for v0m in (2.0, 2.1, 2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5):
    a0 = v0m * v_lim / hv_steady(150.0)
    x = [0.0 if n < 512 else (a0*math.sin(2*math.pi*150.0*n/SR) + a2*math.sin(2*math.pi*600.0*n/SR)) for n in range(N)]
    yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                     ("LSM", P0+23, 1.0), ("LSM", P0+22, 30.0), ("LSM", 1048577, 20.0)])
    # Check each of the 5 periodic blocks b=8..12!
    gs = [proj_amp(yv, 600.0, b*256, 256) / proj_amp(yu, 600.0, b*256, 256) for b in range(8, 13)]
    print(f"  v0={v0m:4.2f}: " + " ".join(f"b{b}:{gs[b-8]:.4f}" for b in range(8, 13)))
