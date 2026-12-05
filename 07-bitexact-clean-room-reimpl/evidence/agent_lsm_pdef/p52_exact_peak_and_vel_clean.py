import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

# Exact Band 4 320-pt IDFT tap
W4 = [0.0] * 161
for k in range(161):
    if k >= 13: W4[k] = 1.0
    elif k > 6: W4[k] = 0.5 * (1.0 - math.cos(math.pi * (k - 6) / 7.0))
def h4_tap(lag):
    s = W4[0] + W4[160] * ((-1) ** lag)
    for k in range(1, 160):
        s += 2.0 * W4[k] * math.cos(2.0 * math.pi * k * lag / 320.0)
    return s / 320.0

print("=== 1. ZERO-PERTURBATION exact g4[i] on PeakOnly single impulse (2.0 at 2048) ===")
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ("LSM", 1048587, 0.0),
]
Nq = 4096
x0 = array.array("f", [0.0] * (Nq * 4))
x0[2048 * 4] = 2.0
y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
eff_amp = 1.0 - 10.0**(-36.0/20.0)
g4_wf = (eff_amp - 2.0 * (1.0 - h4_tap(0))) / (2.0 * h4_tap(0))
print(f"g4_wf = {g4_wf:.9f}, 0.99*g4_wf = {0.99*g4_wf:.9f}")

# Print exact g4[2400 + lag] for lags where |h4_tap(lag)| > 0.002!
pts = []
for lag in range(-159, 160):
    h = h4_tap(lag)
    i = 2400 + lag
    if lag == 0:
        g = (y0[i*4] - 2.0 * (1.0 - h)) / (2.0 * h)
    elif abs(h) > 0.002:
        g = 1.0 + y0[i*4] / (2.0 * h)
    else:
        continue
    pts.append((i, lag, g))

# Show samples around chunk boundary 2304 (lag=-96) and around 2400 (lag=0) and around 2559 (lag=+159)!
print("Selected exact g4[i] across [2241..2559] (chunk 8 ends 2303, chunk 9 = 2304..2559):")
for idx in range(len(pts)):
    i, lag, g = pts[idx]
    if i <= 2260 or (2295 <= i <= 2315) or (2395 <= i <= 2412) or i >= 2530:
        dg = (g - pts[idx-1][2]) / (i - pts[idx-1][0]) if idx > 0 else 0.0
        print(f"  i={i:4d} (lag={lag:+4d}): g4={g:.9f}, g4/g4_wf={g/g4_wf:.9f}, dg/di={dg:+.9f}")

# Also test changing FastReleaseTime (pid 1048577) from 200 ms to 20 ms and 2000 ms to see if that tiny slope depends on FastReleaseTime!
print("\n=== 1b. Does the tiny g4 creep inside [2304..2559] depend on FastReleaseTime or SlowReleaseTime?! ===")
for name, pid, val in [
    ("FastRel=200ms (def)", 1048577, 200.0),
    ("FastRel=20ms",        1048577, 20.0),
    ("FastRel=2000ms",      1048577, 2000.0),
    ("LowRel=10ms",         1048594, 10.0),
    ("SlowRel=1000ms",      1048578, 1000.0),
    ("AttackTime=1.0ms",    1048593, 1.0),
]:
    y = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                       overrides=ov_pk + [("LSM", pid, val)])
    h0 = h4_tap(0); h5 = h4_tap(5); h_m50 = h4_tap(-50); h_p50 = h4_tap(50)
    g0 = (y[2400*4] - 2.0*(1.0-h0)) / (2.0*h0)
    g5 = 1.0 + y[2405*4] / (2.0*h5)
    gm = 1.0 + y[2350*4] / (2.0*h_m50) if abs(h_m50)>1e-4 else 0
    gp = 1.0 + y[2450*4] / (2.0*h_p50) if abs(h_p50)>1e-4 else 0
    print(f"  {name:22s}: g(2350)={gm:.8f}, g(2400)={g0:.8f}, g(2405)={g5:.8f}, g(2450)={gp:.8f}, dg(0->5)={g5-g0:+.8f}")

print("\n=== 2. TRUE steady-state VelOnly (32768 samples = 0.68s, FastRel=20ms so zero transient!) ===")
ov_vel_ss = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 30.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 20.0), ("LSM", 1048594, 20.0),
]
# Compute exact bilinear |H_v(f)| from bank 12288 AND compare with oracle steady gain!
rdc = float(params[12289]["val"]); bl = float(params[12292]["val"])
mms = float(params[12293]["val"]) * 1e-3; rms = float(params[12294]["val"]); kms = float(params[12295]["val"])
le  = float(params[12290]["val"]) * 1e-3  # mH -> H? check value!
r2  = float(params[12291]["val"]); l2 = float(params[12296]["val"]) if 12296 in params else 0.0
vfs0 = float(params[1058816]["val"]); vlim0 = float(params[1058825]["val"])
print(f"Bank 12288: Rdc={rdc}, Le_raw={params[12290]['val']}, R2={r2}, Bl={bl}, Mms={mms*1e3}g, Rms={rms}, Kms={kms}")
for pid in range(12288, 12304):
    if pid in params:
        print(f"  {pid}: {params[pid]['name']} = {params[pid]['val']}")

def hv_bilin(f):
    g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
    b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
    w = 2*math.pi*f/fs
    num = complex(b0 + b2*math.cos(2*w), -b2*math.sin(2*w))
    den = complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
    return abs(num/den)

def hv_ct(f):
    # Continuous-time 2nd order without Le
    w = 2*math.pi*f
    s = complex(0, w)
    return abs((bl/rdc) * s / (mms*s*s + (rms + bl*bl/rdc)*s + kms))

N16 = 16384
for f_hz in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0, 4000.0):
    xt = array.array("f", [0.0] * (N16 * 4))
    for i in range(N16):
        xt[i*4] = 0.50 * min(1.0, i/1000.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
    r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel_ss)
    s0, s1 = 10240, 15360
    re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    amp_out = math.hypot(re, im)
    v_pred_bilin = amp_out * vfs0 * hv_bilin(f_hz)
    v_pred_ct    = amp_out * vfs0 * hv_ct(f_hz)
    print(f"  f={f_hz:6.1f} Hz: g_or={amp_out/0.50:.6f} | v_out(bilin)={v_pred_bilin:.7f} (ratio to Vlim0={v_pred_bilin/vlim0:.6f}) | ratio(ct)={v_pred_ct/vlim0:.6f}")
