import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
N = 48000
rng = random.Random(12345)
wn = [rng.gauss(0.0, 1.0) for _ in range(N)]

def measure_g(ch2_sig):
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i * 4 + 0] = 0.50 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        x[i * 4 + 2] = ch2_sig[i]
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ]
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                       protection="default", pilot="off", overrides=ov)
    r_in = math.sqrt(sum(x[i * 4] ** 2 for i in range(36000, 44000)) / 8000)
    r_out = math.sqrt(sum(y[i * 4] ** 2 for i in range(36000, 44000)) / 8000)
    return r_out / r_in

# Map g -> equivalent WN dBFS using calibration table!
print("=== 1. Exact g -> WN_dBFS calibration ===")
cal = []
for db in range(-52, -33, 2):
    amp = 10.0 ** (db / 20.0)
    g = measure_g([v * amp for v in wn])
    cal.append((db, g))
    print(f"  WN {db:+3d} dBFS -> g = {g:.5f} (E_mask_ref = {db + 90.41:.2f} dB)")

def g_to_eq_db(g):
    if g <= cal[0][1] + 1e-4: return -99.0
    if g >= cal[-1][1] - 1e-4: return +99.0
    for j in range(len(cal) - 1):
        d0, g0 = cal[j]
        d1, g1 = cal[j+1]
        if g0 <= g <= g1 and g1 > g0 + 1e-6:
            return d0 + (d1 - d0) * (g - g0) / (g1 - g0)
    return -99.0

print("\n=== 2. WN @ -40 dBFS + 5 kHz tone @ X dBFS (slope of E_mask vs SFM!) ===")
amp_wn = 10.0 ** (-40.0 / 20.0)
wn40 = [v * amp_wn for v in wn]
for xdb in (-45, -40, -35, -30, -25, -20, -15, -10):
    at = 10.0 ** (xdb / 20.0) * math.sqrt(2.0)
    sig = [wn40[i] + at * math.sin(2.0 * math.pi * 5000.0 * i / fs) for i in range(N)]
    g = measure_g(sig)
    eq = g_to_eq_db(g)
    # In 3..10kHz (BW=7/24), WN power is 10^-4 * 7/24 = 2.917e-5; tone power is 10^(xdb/10)
    p_wn = (10.0 ** (-40.0 / 10.0)) * (7.0 / 24.0)
    p_t = 10.0 ** (xdb / 10.0)
    am_delta = 10.0 * math.log10((p_wn + p_t) / p_wn)
    print(f"  WN-40 + 5kHz@{xdb:+3d} dBFS: g={g:.5f} -> eq_WN={eq:+6.2f} dBFS (drop={eq-(-40.0):+6.2f} dB, AM_rise={am_delta:+6.2f} dB)")

print("\n=== 3. Exact FFT size via K tones across 3.2..9.8 kHz @ -30 dBFS ===")
for K in (8, 9, 10, 11, 12, 13, 14, 15, 16):
    freqs = [3200.0 + (6600.0 * j / (K - 1)) for j in range(K)]
    phs = [rng.uniform(0, 2 * math.pi) for _ in range(K)]
    sc = (10.0 ** (-30.0 / 20.0)) * math.sqrt(2.0 / K)
    sig = [0.0] * N
    for fr, ph in zip(freqs, phs):
        w = 2.0 * math.pi * fr / fs
        for i in range(N):
            sig[i] += math.sin(w * i + ph)
    sig = [v * sc for v in sig]
    g = measure_g(sig)
    print(f"  K={K:2d} (spacing={6600.0/(K-1):5.1f} Hz): g={g:.5f}, eq_WN={g_to_eq_db(g):+6.2f} dBFS")

print("\n=== 4. Band edges (why was 3..10 kHz lower than fullband WN?) ===")
def band_noise(f_lo, f_hi, rms_in_band, step_hz=50.0):
    freqs = []
    f = f_lo
    while f <= f_hi:
        freqs.append((f, rng.uniform(0, 2 * math.pi)))
        f += step_hz
    scale = rms_in_band * math.sqrt(2.0 / len(freqs))
    out = [0.0] * N
    for fr, ph in freqs:
        w = 2.0 * math.pi * fr / fs
        for i in range(N):
            out[i] += math.sin(w * i + ph)
    return [v * scale for v in out]

# Constant PSD = -40 dBFS fullband WN -> power in [f_lo, f_hi] is 10^-4 * (f_hi - f_lo)/24000
for flo, fhi in ((3000, 10000), (2500, 10500), (2000, 12000), (1000, 15000)):
    rms_b = math.sqrt((10.0 ** (-40.0 / 10.0)) * (fhi - flo) / 24000.0)
    g = measure_g(band_noise(flo, fhi, rms_b, 50.0))
    print(f"  Constant-PSD [{flo:5d}..{fhi:5d}] Hz (eq -40 WN): g={g:.5f}, eq_WN={g_to_eq_db(g):+6.2f} dBFS")
