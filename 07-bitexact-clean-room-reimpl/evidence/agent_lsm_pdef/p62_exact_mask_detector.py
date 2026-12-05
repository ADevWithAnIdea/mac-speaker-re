import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = float(params[12289]["val"]); bl = float(params[12292]["val"])
mms = float(params[12293]["val"]) * 1e-3; rms = float(params[12294]["val"]); kms = float(params[12295]["val"])
vfs0 = float(params[1058816]["val"])

def hv_bilin(f):
    g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
    b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
    w = 2*math.pi*f/fs
    num = complex(b0 + b2*math.cos(2*w), -b2*math.sin(2*w))
    den = complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
    return abs(num/den)

hv521 = hv_bilin(521.0)
ov_clean = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.10), ("LSM", 1058827, 0.20),
    ("LSM", 1058828, 20.0), ("LSM", 1058829, 40.0), ("LSM", 1058830, 60.0), ("LSM", 1058831, 80.0),
    ("LSM", 1060871, 0.005), ("LSM", 1060872, 0.005),
]
N = 24576
rng = random.Random(99)

def band_noise(f_lo, f_hi, rms_amp, step_hz=35.0):
    freqs = []
    f = f_lo
    while f <= f_hi:
        freqs.append((f, rng.uniform(0, 2*math.pi)))
        f += step_hz
    sc = rms_amp * math.sqrt(2.0 / len(freqs))
    out = [0.0] * N
    for fr, ph in freqs:
        w = 2.0 * math.pi * fr / fs
        for i in range(N):
            out[i] += math.sin(w * i + ph)
    return [v * sc for v in out]

def measure_e(ch2_sig, extra=None):
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4 + 0] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        x[i*4 + 2] = ch2_sig[i]
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                       protection="default", pilot="off", overrides=ov_clean + (extra or []))
    s0, s1 = 16384, 22528
    re = sum(y[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(y[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    ve = math.hypot(re, im) * vfs0 * hv521
    if ve <= 0.0505: return ve, -1.0
    if ve <= 0.10: return ve, 20.0 + 20.0 * (ve - 0.05) / 0.05
    if ve <= 0.20: return ve, 40.0 + 20.0 * (ve - 0.10) / 0.10
    return ve, 60.0 + 20.0 * (ve - 0.20) / 1.80

print("=== 1. Frequency response W_mask(f): narrowband 500 Hz noise with MaskBand=[f-250..f+250] @ -40 dBFS ===")
amp40 = 10.0 ** (-40.0 / 20.0)
for fc in (1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 12000):
    bn = band_noise(fc - 250, fc + 250, amp40, 20.0)
    ve, e = measure_e(bn, extra=[("LSM", 1060869, float(fc - 250)), ("LSM", 1060870, float(fc + 250))])
    print(f"  fc={fc:5d} Hz (MaskBand=[{fc-250:5d}..{fc+250:5d}]): v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 2. Sliding 2000 Hz noise window @ -20 dBFS inside DEFAULT MaskBand=[3000..10000] ===")
amp20 = 10.0 ** (-20.0 / 20.0)
for flo in (2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 8000):
    fhi = flo + 2000
    ve, e = measure_e(band_noise(flo, fhi, amp20, 40.0))
    print(f"  Noise [{flo:5d}..{fhi:5d}] @ -20 dBFS: v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 3. Sliding 2000 Hz noise window @ -20 dBFS when MaskBand=[3000..10000] -> test ALSO 3000..5000 + 8000..10000 (split!) ===")
bn_lo = band_noise(3000, 5000, amp20 / math.sqrt(2), 40.0)
bn_hi = band_noise(8000, 10000, amp20 / math.sqrt(2), 40.0)
ve_s, e_s = measure_e([bn_lo[i] + bn_hi[i] for i in range(N)])
print(f"  Split [3..5k] + [8..10k] @ -20 dBFS: v_eff={ve_s:.5f}, E_mask={e_s:6.2f} dB")

print("\n=== 4. Step onset & release ODE of ch2 WN (-45 dBFS ON at 0.1s, OFF at 0.4s) ===")
# Use DEFAULT MaskAttack=0.075s, MaskRelease=0.300s, MaskAttackFast=15, MaskAttackRange=75!
N_env = 48000  # 1.0s
wn_long = [rng.gauss(0.0, 1.0) for _ in range(N_env)]
amp45 = 10.0 ** (-45.0 / 20.0)
for label, ex in [
    ("Default (Atk=75ms, Rel=300ms, Fast=15, Rng=75)", [("LSM", 1060871, 0.075), ("LSM", 1060872, 0.300)]),
    ("Atk=200ms, Rel=300ms, Fast=15, Rng=75",          [("LSM", 1060871, 0.200), ("LSM", 1060872, 0.300)]),
    ("Atk=200ms, Rel=300ms, Fast=5,  Rng=75",          [("LSM", 1060871, 0.200), ("LSM", 1060872, 0.300), ("LSM", 1060891, 5.0)]),
    ("Atk=200ms, Rel=300ms, Fast=15, Rng=20",          [("LSM", 1060871, 0.200), ("LSM", 1060872, 0.300), ("LSM", 1060892, 20.0)]),
]:
    x = array.array("f", [0.0] * (N_env * 4))
    for i in range(N_env):
        x[i*4 + 0] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        if 4800 <= i < 24000:
            x[i*4 + 2] = amp45 * wn_long[i]
    # Use fast limiter release (10 ms) so limiter tracks E_mask(t) instantaneously!
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                       overrides=ov_clean + [("LSM", 1048577, 10.0)] + ex)
    # Sample E_mask(t) at key timestamps around onset (0.10s) and offset (0.50s)!
    pts = []
    for t_ms in (100, 110, 125, 150, 200, 300, 490, 510, 525, 550, 600, 700, 800):
        s0 = int(t_ms * 48); s1 = s0 + 512
        re = sum(y[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / 512
        im = sum(y[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / 512
        ve = math.hypot(re, im) * vfs0 * hv521
        if ve <= 0.0505: e = 20.0
        elif ve <= 0.10: e = 20.0 + 20.0*(ve-0.05)/0.05
        else: e = 40.0 + 20.0*(ve-0.10)/0.10
        pts.append(f"{t_ms}:{e:.1f}")
    print(f"  {label}")
    print("    " + " ".join(pts))
