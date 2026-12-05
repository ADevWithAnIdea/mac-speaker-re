import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = float(params[12289]["val"]); bl = float(params[12292]["val"])
mms = float(params[12293]["val"]) * 1e-3; rms = float(params[12294]["val"]); kms = float(params[12295]["val"])
vfs0 = float(params[1058816]["val"]); vlim0 = float(params[1058825]["val"])

def hv_bilin(f, r=rdc, b=bl, m=mms, rm=rms, k=kms):
    g0 = b / (r * m); d1 = (rm + b*b/r) / m; w0sq = k / m
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
    b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
    w = 2*math.pi*f/fs
    num = complex(b0 + b2*math.cos(2*w), -b2*math.sin(2*w))
    den = complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
    return abs(num/den)

print("=== 1. VelOnly with FastReleaseTime=2000ms (ZERO release ripple!) across freqs & amps ===")
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0),
]
N = 16384
for f_hz in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0, 4000.0, 8000.0, 12000.0):
    # Drive with smooth-ramped sine so there is NO turn-on overshoot!
    # Choose amplitude so v_peak ~ 0.15 m/s (3x above Vlim0 = 0.04558)
    amp = min(0.9, 0.15 / (vfs0 * hv_bilin(f_hz)))
    xt = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        env = min(1.0, i / 4096.0)
        xt[i*4] = amp * env * math.sin(2.0 * math.pi * f_hz * i / fs)
    r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
    s0, s1 = 10240, 15360
    re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    a_out = math.hypot(re, im)
    v_bil = a_out * vfs0 * hv_bilin(f_hz)
    # Also compute forward-Euler / matched-z / continuous-time ratios at high freq!
    w = 2*math.pi*f_hz; s = complex(0, w)
    hv_c = abs((bl/rdc)*s / (mms*s*s + (rms+bl*bl/rdc)*s + kms))
    print(f"  f={f_hz:7.1f} Hz (amp={amp:.3f}): g={a_out/amp:.6f} | v_bil/Vlim0={v_bil/vlim0:.7f} | v_ct/Vlim0={a_out*vfs0*hv_c/vlim0:.7f}")

print("\n=== 2. Check parameter sensitivity on UNSATURATED 600 Hz & 4000 Hz (does ParasiticResistance or Temp matter?) ===")
for f_hz in (600.0, 4000.0):
    amp = 0.15 / (vfs0 * hv_bilin(f_hz))
    xt = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xt[i*4] = amp * min(1.0, i / 4096.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
    for label, extra in [
        ("default", []),
        ("Rpar=0", [("LSM", 1058817, 0.0)]),
        ("Rpar=2.0", [("LSM", 1058817, 2.0)]),
        ("FastRel=20ms", [("LSM", 1048577, 20.0)]),
        ("FastRel=200ms", [("LSM", 1048577, 200.0)]),
        ("FastRel=2000ms", [("LSM", 1048577, 2000.0)]),
        ("LookAhead=0ms", [("LSM", 1048592, 0.0)]),
        ("AttackTime=1ms", [("LSM", 1048593, 1.0)]),
    ]:
        r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v + extra)
        s0, s1 = 10240, 15360
        re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        a_out = math.hypot(re, im)
        v_bil = a_out * vfs0 * hv_bilin(f_hz)
        print(f"  f={f_hz:6.1f} {label:16s}: v_bil/Vlim0 = {v_bil/vlim0:.7f}")

print("\n=== 3. VelOnly single impulse (1.0 at n=2048): exact v_peak vs output gain! ===")
# Check what happens on a single impulse under VelOnly!
xi = array.array("f", [0.0] * (4096 * 4))
xi[2048 * 4] = 1.0
ri = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
# Compare ri vs impulse response!
peak_val = max(abs(ri[i*4]) for i in range(2200, 2600))
print(f"  VelOnly imp=1.0: y[2400]={ri[2400*4]:.8f}, max|y|={peak_val:.8f}")
# Compute exact bilinear H_v(z) impulse response peak for imp=1.0!
g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
z1 = z2 = 0.0
v_ir = []
for i in range(500):
    u = vfs0 if i == 0 else 0.0
    y = b0*u + z1; z1 = -a1*y + z2; z2 = b2*u - a2*y
    v_ir.append(y)
print(f"  Bilinear H_v(z) impulse peak = {max(abs(v) for v in v_ir):.8f} m/s (at lag {max(range(500), key=lambda k: abs(v_ir[k]))}), Vlim0 = {vlim0:.8f}")
