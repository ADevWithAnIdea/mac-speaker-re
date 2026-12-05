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

def measure_e(ch2_sig, f_ch0=521.0, extra=None):
    hv0 = hv_bilin(f_ch0)
    amp0 = 0.40 * (hv_bilin(521.0) / hv0)
    amp0 = min(amp0, 0.90)
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4 + 0] = amp0 * math.sin(2.0 * math.pi * f_ch0 * i / fs)
        x[i*4 + 2] = ch2_sig[i]
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                       protection="default", pilot="off", overrides=ov_clean + (extra or []))
    s0, s1 = 16384, 22528
    re = sum(y[i*4] * math.cos(2*math.pi*f_ch0*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(y[i*4] * math.sin(2*math.pi*f_ch0*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    ve = math.hypot(re, im) * vfs0 * hv0
    if ve <= 0.0505: return ve, -1.0
    if ve <= 0.10: return ve, 20.0 + 20.0 * (ve - 0.05) / 0.05
    if ve <= 0.20: return ve, 40.0 + 20.0 * (ve - 0.10) / 0.10
    return ve, 60.0 + 20.0 * (ve - 0.20) / 1.80

amp20 = 10.0 ** (-20.0 / 20.0)
bn_3_5 = band_noise(3000, 5000, amp20, 40.0)
bn_6_8 = band_noise(6000, 8000, amp20, 40.0)
bn_8_10 = band_noise(8000, 10000, amp20, 40.0)

print("=== 1. Does ch0 frequency (300 vs 521 vs 900 Hz) affect [3..5k] vs [6..8k]? ===")
for f0 in (300.0, 521.0, 900.0):
    _, e1 = measure_e(bn_3_5, f_ch0=f0)
    _, e2 = measure_e(bn_6_8, f_ch0=f0)
    print(f"  ch0={f0:5.0f} Hz: ch2[3..5k]->E={e1:6.2f}, ch2[6..8k]->E={e2:6.2f}")

print("\n=== 2. Check ch2 MaskBand=[6000..10000] vs [3000..7000] vs [3000..10000] on [6..8k] and [8..10k]! ===")
for mlo, mhi in ((3000, 10000), (6000, 10000), (5000, 10000), (4000, 10000), (3000, 6000)):
    ex = [("LSM", 1060869, float(mlo)), ("LSM", 1060870, float(mhi))]
    _, e1 = measure_e(bn_3_5, extra=ex)
    _, e2 = measure_e(bn_6_8, extra=ex)
    _, e3 = measure_e(bn_8_10, extra=ex)
    print(f"  MaskBand=[{mlo:4d}..{mhi:5d}]: [3..5k]->{e1:6.2f} | [6..8k]->{e2:6.2f} | [8..10k]->{e3:6.2f}")

print("\n=== 3. Check ALL ch2 parameters in bank 1036 and 13312! Does ch2 Bl/Mms/Kms/Rdc affect masking? ===")
wn40 = [rng.gauss(0.0, 10.0**(-40.0/20.0)) for _ in range(N)]
for label, ex in [
    ("default ch2 TS", []),
    ("ch2 Bl * 2", [("LSM", 13316, float(params[13316]["val"]) * 2.0)]),
    ("ch2 Mms * 2", [("LSM", 13317, float(params[13317]["val"]) * 2.0)]),
    ("ch2 Kms * 2", [("LSM", 13319, float(params[13319]["val"]) * 2.0)]),
    ("ch2 Rdc * 2", [("LSM", 13313, float(params[13313]["val"]) * 2.0)]),
    ("ch2 Vfs * 2", [("LSM", 1060864, float(params[1060864]["val"]) * 2.0)]),
]:
    _, e = measure_e(wn40, extra=ex)
    print(f"  {label:20s}: E_mask(WN -40) = {e:6.2f} dB")

print("\n=== 4. Fine sweep of single 500 Hz noise [fc-250..fc+250] inside fixed MaskBand=[3000..10000] @ 0 dBFS! ===")
# Wait: earlier @ -20 dBFS narrowband gave <=20 dB. What about @ 0 dBFS?!
for fc in (3000, 3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000):
    bn = band_noise(fc - 250, fc + 250, 0.5, 25.0)
    _, e = measure_e(bn)
    print(f"  500Hz noise @ fc={fc:5d} Hz (0.5 RMS): E_mask = {e:6.2f} dB")
