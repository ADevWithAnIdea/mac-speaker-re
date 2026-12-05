import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
N = 48000  # 1.0 s

def measure_vlim_for_ch2(label, ch2_sig):
    # Drive ch0 with 521 Hz @ 0.30 (well above Vlim0=0.0456, Vlim1=0.097, Vlim2=0.203)
    # Measure steady-state gain on ch0 in last 0.25s -> infer effective V_lim!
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
    # Compare steady-state RMS in frames [36000..44000] vs input RMS
    r_in = math.sqrt(sum(x[i * 4] ** 2 for i in range(36000, 44000)) / 8000)
    r_out = math.sqrt(sum(y[i * 4] ** 2 for i in range(36000, 44000)) / 8000)
    g = r_out / r_in
    g_db = 20.0 * math.log10(max(g, 1e-9))
    print(f"  {label:42s}: g = {g:.4f} ({g_db:+6.2f} dB)")
    return g

rng = random.Random(12345)
wn = [rng.gauss(0.0, 1.0) for _ in range(N)]

# Band-limit helper using simple sum of random-phase cosines on 10 Hz grid (exact spectrum!)
def band_noise(f_lo, f_hi, rms_amp, step_hz=25.0):
    freqs = []
    f = f_lo
    while f <= f_hi:
        freqs.append((f, rng.uniform(0, 2 * math.pi)))
        f += step_hz
    scale = rms_amp * math.sqrt(2.0 / len(freqs))
    out = [0.0] * N
    for fr, ph in freqs:
        w = 2.0 * math.pi * fr / fs
        for i in range(N):
            out[i] += math.sin(w * i + ph)
    return [v * scale for v in out]

print("=== Probe 46: Exact Masking Detector Black-Box Identification ===")
# Baseline: silent ch2
measure_vlim_for_ch2("0. Silent ch2 (Vlim0 baseline)", [0.0] * N)

# 1. White noise at -50, -40, -30 dBFS (RMS)
for db in (-55, -50, -45, -40, -35):
    amp = 10.0 ** (db / 20.0)
    measure_vlim_for_ch2(f"1. Fullband WN @ {db} dBFS", [v * amp for v in wn])

# 2. CRITICAL TEST: -45 dBFS WN + HUGE -10 dBFS 5 kHz pure tone!
amp_wn = 10.0 ** (-45.0 / 20.0)
amp_t  = 10.0 ** (-10.0 / 20.0) * math.sqrt(2.0)
wn45 = [v * amp_wn for v in wn]
wn45_plus_tone = [wn45[i] + amp_t * math.sin(2.0 * math.pi * 5000.0 * i / fs) for i in range(N)]
measure_vlim_for_ch2("2a. WN @ -45 dBFS + 5kHz tone @ -10 dBFS", wn45_plus_tone)

# 2b. -45 dBFS WN + 3 huge chime tones (3.1k, 5.8k, 7.9k @ -10 dBFS)
wn45_plus_3 = [
    wn45[i] + (amp_t / math.sqrt(3.0)) * (
        math.sin(2.0 * math.pi * 3100.0 * i / fs)
        + math.sin(2.0 * math.pi * 5800.0 * i / fs)
        + math.sin(2.0 * math.pi * 7900.0 * i / fs)
    )
    for i in range(N)
]
measure_vlim_for_ch2("2b. WN @ -45 dBFS + 3 tones @ -10 dBFS", wn45_plus_3)

# 3. Half-band noise tests (same TOTAL RMS = -45 dBFS in-band!)
# Full 3..10 kHz has BW = 7 kHz, vs fullband 0..24 kHz (BW ratio = 7/24 = -5.35 dB).
# So -45 dBFS fullband WN has -50.35 dBFS inside 3..10 kHz.
amp_in = 10.0 ** (-50.35 / 20.0)
measure_vlim_for_ch2("3a. Band noise 3.0..10.0 kHz (same E_in)", band_noise(3000, 10000, amp_in, 50.0))
measure_vlim_for_ch2("3b. Band noise 3.0..6.5 kHz  (same E_in)", band_noise(3000, 6500, amp_in, 50.0))
measure_vlim_for_ch2("3c. Band noise 6.5..10.0 kHz (same E_in)", band_noise(6500, 10000, amp_in, 50.0))
measure_vlim_for_ch2("3d. Narrow noise 4.5..5.5 kHz (same E_in)", band_noise(4500, 5500, amp_in, 25.0))
measure_vlim_for_ch2("3e. Narrow noise 4.5..5.5 kHz (+20 dB)", band_noise(4500, 5500, amp_in * 10.0, 25.0))

# 4. Number of tones test (same total RMS = -30 dBFS across 3.2..9.8 kHz!)
for K in (1, 2, 4, 8, 16, 32):
    freqs = [3200.0 + (6600.0 * j / max(K - 1, 1)) if K > 1 else 5000.0 for j in range(K)]
    phs = [rng.uniform(0, 2 * math.pi) for _ in range(K)]
    sc = (10.0 ** (-30.0 / 20.0)) * math.sqrt(2.0 / K)
    sig = [0.0] * N
    for fr, ph in zip(freqs, phs):
        w = 2.0 * math.pi * fr / fs
        for i in range(N):
            sig[i] += math.sin(w * i + ph)
    sig = [v * sc for v in sig]
    measure_vlim_for_ch2(f"4. K={K:2d} tones in 3.2..9.8kHz @ -30 dBFS", sig)
