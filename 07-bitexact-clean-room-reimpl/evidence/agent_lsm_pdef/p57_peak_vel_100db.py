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

def hv_bilin(f):
    g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
    b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
    w = 2*math.pi*f/fs
    num = complex(b0 + b2*math.cos(2*w), -b2*math.sin(2*w))
    den = complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
    return abs(num/den)

print("=== 1. Test if pre-roll=160 depends on AttackTime or LookAhead (at f=100 Hz & 150 Hz)! ===")
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0),
]
N = 16384
for f_hz in (100.0, 150.0):
    a_th = vlim0 / (vfs0 * hv_bilin(f_hz))
    amp = 2.0 * a_th
    xt = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xt[i*4] = amp * min(1.0, i / 4096.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
    for label, extra in [
        ("Attack=3.333ms (def)", []),
        ("Attack=1.0ms (48)", [("LSM", 1048593, 1.0)]),
        ("Attack=2.0ms (96)", [("LSM", 1048593, 2.0)]),
        ("Attack=5.0ms (240)", [("LSM", 1048593, 5.0)]),
        ("LookAhead=0ms", [("LSM", 1048592, 0.0)]),
        ("LookAhead=2ms", [("LSM", 1048592, 2.0)]),
    ]:
        r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v + extra)
        s0, s1 = 10240, 15360
        re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        a_out = math.hypot(re, im)
        vr = a_out / a_th
        print(f"  f={f_hz:5.1f} {label:22s}: v_out/Vlim0={vr:.7f}, 1/vr={1.0/vr:.7f}")

print("\n=== 2. Simulate PeakOnly single impulse (2.0) with exact Chunk-k 0.99*g_wf + Chunk-(k+1) release->1.00*g_wf! ===")
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ("LSM", 1048587, 0.0),
]
Nq = 4096
xp = array.array("f", [0.0] * (Nq * 4))
xp[2048 * 4] = 2.0
ref_p = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)

# Build exact Band 4 tap (lag = -159..+159)
W4 = [0.0] * 161
for k in range(161):
    if k >= 13: W4[k] = 1.0
    elif k > 6: W4[k] = 0.5 * (1.0 - math.cos(math.pi * (k - 6) / 7.0))
h4 = []
for lag in range(-159, 160):
    s = W4[0] + W4[160] * ((-1) ** lag)
    for k in range(1, 160):
        s += 2.0 * W4[k] * math.cos(2.0 * math.pi * k * lag / 320.0)
    h4.append(s / 320.0)

eff_amp = 1.0 - 10.0**(-36.0/20.0)
g4_wf = (eff_amp - 2.0 * (1.0 - h4[159])) / (2.0 * h4[159])
alpha_rel = math.exp(-math.log(100.0) / (200.0 * 1e-3 * fs))

# Compare release start offset (i=2304 vs 2303) and exact g4(i) over [2241..2559]!
for rel_start in (2303, 2304, 2305):
    pred_ch0 = [0.0] * Nq
    g = 1.0
    for i in range(Nq):
        if 2048 <= i < 2208:
            k = i - 2048
            frac = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 160.0))
            g = 1.0 + frac * (0.99 * g4_wf - 1.0)
        elif 2208 <= i < rel_start:
            g = 0.99 * g4_wf
        elif rel_start <= i < 2560:
            g = g4_wf - alpha_rel * (g4_wf - g)
        elif i >= 2560:
            g = 1.0 - alpha_rel * (1.0 - g)
        lag = i - 2400
        if -159 <= lag <= 159:
            u4 = 2.0 * h4[lag + 159]
            u03 = (2.0 if lag == 0 else 0.0) - u4
            pred_ch0[i] = u03 + g * u4
    ref_ch0 = array.array("f", [ref_p[i*4] for i in range(Nq)])
    prd_ch0 = array.array("f", pred_ch0)
    res = oracle.compare_f32(ref_ch0, prd_ch0)
    print(oracle.fmt_cmp(f"PeakOnly imp=2.0 (rel_start={rel_start})", res))
