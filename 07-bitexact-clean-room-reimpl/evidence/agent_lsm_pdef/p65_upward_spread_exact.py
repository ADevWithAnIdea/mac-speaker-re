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
    ("LSM", 1058828, 0.0), ("LSM", 1058829, 30.0), ("LSM", 1058830, 60.0), ("LSM", 1058831, 90.0),
    ("LSM", 1060871, 0.005), ("LSM", 1060872, 0.005),
]
N = 24576
rng = random.Random(42)

def band_noise(f_lo, f_hi, rms_amp, step_hz=30.0):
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

def measure_e(ch2_sig, mlo, mhi):
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4 + 0] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        x[i*4 + 2] = ch2_sig[i]
    ex = [("LSM", 1060869, float(mlo)), ("LSM", 1060870, float(mhi))]
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                       protection="default", pilot="off", overrides=ov_clean + ex)
    s0, s1 = 16384, 22528
    re = sum(y[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(y[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    ve = math.hypot(re, im) * vfs0 * hv521
    if ve <= 0.0503: return ve, -1.0
    if ve <= 0.10: return ve, 0.0 + 30.0 * (ve - 0.05) / 0.05
    if ve <= 0.20: return ve, 30.0 + 30.0 * (ve - 0.10) / 0.10
    return ve, 60.0 + 30.0 * (ve - 0.20) / 1.80

def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)

amp25 = 10.0 ** (-25.0 / 20.0)
print("=== 1. EXACT UPWARD SPREAD: Noise [3000..4000] @ -25 dBFS, MaskBandMin=3000, sweep MaskBandMax! ===")
bn34 = band_noise(3000, 4000, amp25, 25.0)
for mhi in (4000, 4500, 5000, 6000, 7000, 8000, 10000, 12000, 15000):
    ve, e = measure_e(bn34, 3000, mhi)
    print(f"  MaskBand=[3000..{mhi:5d}] (dBark from 4k={bark(mhi)-bark(4000):+5.2f}): v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 2. EXACT DOWNWARD SPREAD: Noise [8000..10000] @ -25 dBFS, MaskBandMax=10000, sweep MaskBandMin! ===")
bn810 = band_noise(8000, 10000, amp25, 35.0)
for mlo in (8000, 7500, 7000, 6500, 6000, 5000, 4000, 3000):
    ve, e = measure_e(bn810, mlo, 10000)
    print(f"  MaskBand=[{mlo:4d}..10000] (dBark from 8k={bark(mlo)-bark(8000):+5.2f}): v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 3. LEVEL TEST: Noise [3000..4000] @ -45, -35, -25, -15 dBFS with MaskBand=[3000..10000]! ===")
for db in (-45, -35, -25, -15):
    a = 10.0 ** (db / 20.0)
    ve, e = measure_e([v * (a / amp25) for v in bn34], 3000, 10000)
    print(f"  Noise [3..4k] @ {db:+3d} dBFS in MaskBand[3..10k]: v_eff={ve:.5f}, E_mask={e:6.2f} dB (E - dBFS = {e-db:+6.2f})")
