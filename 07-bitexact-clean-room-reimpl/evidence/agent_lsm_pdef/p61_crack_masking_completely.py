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
# MaxVelocityAttenuation is pid 1058838! Set it to 40 dB so g NEVER clamps!
ov_base = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
]

N = 32768
rng = random.Random(12345)
wn = [rng.gauss(0.0, 1.0) for _ in range(N)]

def measure_vlim(ch2_sig, extra=None, amp521=0.40):
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4 + 0] = amp521 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        x[i*4 + 2] = ch2_sig[i]
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                       protection="default", pilot="off", overrides=ov_base + (extra or []))
    s0, s1 = 24576, 30720
    re = sum(y[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(y[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    a_out = math.hypot(re, im)
    v_eff = a_out * vfs0 * hv521
    return v_eff, a_out / amp521

print("=== 1. EXACT UNCLAMPED V_lim(WN_dBFS) curve across ME0..ME3! ===")
# Default ch0: VL=[0.04558, 0.09709, 0.20313], ME=[22.014, 32.928, 41.977, 64.284]
# Notice with amp521=0.40, max V_peak = 0.40 * 15.85 * 0.146 = 0.927 m/s (covers ALL of VL0..VL2..ME3!)
for db in range(-76, -24, 4):
    amp = 10.0 ** (db / 20.0)
    ve, g = measure_vlim([v * amp for v in wn], amp521=0.40)
    print(f"  WN {db:+3d} dBFS: v_eff={ve:.6f} m/s (g={g:.5f})")

# Also check with clean linear ME=[20, 40, 60, 80], VL=[0.05, 0.10, 0.20] to read exact E_mask(WN) in dB!
ov_clean = [
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.10), ("LSM", 1058827, 0.20),
    ("LSM", 1058828, 20.0), ("LSM", 1058829, 40.0), ("LSM", 1058830, 60.0), ("LSM", 1058831, 80.0),
    ("LSM", 1060871, 0.01), ("LSM", 1060872, 0.01),  # fast mask attack/release
]
def vlim_to_e(ve):
    if ve <= 0.0505: return "<=20.0"
    if ve <= 0.10: return f"{20.0 + 20.0*(ve-0.05)/0.05:6.2f}"
    if ve <= 0.20: return f"{40.0 + 20.0*(ve-0.10)/0.10:6.2f}"
    return f">60 ({ve:.3f})"

print("\n=== 2. Clean ME=[20,40,60,80], VL=[0.05,0.10,0.20]: exact E_mask(WN) vs dBFS! ===")
for db in (-75, -70, -65, -60, -55, -50, -45, -40, -35, -30, -25, -20):
    amp = 10.0 ** (db / 20.0)
    ve, _ = measure_vlim([v * amp for v in wn], extra=ov_clean, amp521=0.40)
    print(f"  WN {db:+3d} dBFS: v_eff={ve:.6f} -> E_mask={vlim_to_e(ve)}")

print("\n=== 3. Sweep BANDWIDTH of band-limited noise @ -20 dBFS (total RMS) centered at 5k, 6.5k, 8k! ===")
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

amp20 = 10.0 ** (-20.0 / 20.0)
for fc in (5000.0, 6500.0, 8000.0):
    for bw in (100, 300, 500, 750, 1000, 2000, 4000):
        flo = max(100.0, fc - 0.5*bw); fhi = min(20000.0, fc + 0.5*bw)
        ve, _ = measure_vlim(band_noise(flo, fhi, amp20, 40.0), extra=ov_clean, amp521=0.40)
        print(f"  fc={fc:5.0f} BW={bw:4d} [{flo:5.0f}..{fhi:5.0f}]: v_eff={ve:.6f} -> E_mask={vlim_to_e(ve)}")
# Also full 3..10kHz and 2.5..10.5kHz at -20 dBFS
for flo, fhi in ((3000, 10000), (2500, 10500), (2000, 11000)):
    ve, _ = measure_vlim(band_noise(flo, fhi, amp20, 40.0), extra=ov_clean, amp521=0.40)
    print(f"  Full [{flo:5d}..{fhi:5d}] @ -20 dBFS: v_eff={ve:.6f} -> E_mask={vlim_to_e(ve)}")

print("\n=== 4. Sweep ch2 MaskBandMin..Max on narrow 5000..5500 Hz noise! ===")
bn5 = band_noise(5000, 5500, amp20, 25.0)
for mlo, mhi in ((3000, 10000), (4000, 7000), (4500, 6000), (5000, 5500)):
    ex = ov_clean + [("LSM", 1060869, float(mlo)), ("LSM", 1060870, float(mhi))]
    ve, _ = measure_vlim(bn5, extra=ex, amp521=0.40)
    print(f"  Noise [5000..5500], ch2 MaskBand=[{mlo:4d}..{mhi:5d}]: v_eff={ve:.6f} -> E_mask={vlim_to_e(ve)}")
