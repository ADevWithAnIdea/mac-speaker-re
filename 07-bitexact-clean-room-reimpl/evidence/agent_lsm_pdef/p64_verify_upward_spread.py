import array
import math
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
    if ve <= 0.0503: return ve, -1.0
    if ve <= 0.10: return ve, 0.0 + 30.0 * (ve - 0.05) / 0.05
    if ve <= 0.20: return ve, 30.0 + 30.0 * (ve - 0.10) / 0.10
    return ve, 60.0 + 30.0 * (ve - 0.20) / 1.80

print("=== 1. Single PURE TONE @ 0.5 amp on ch2, default MaskBand=[3000..10000] ===")
for f_tone in (1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000, 10000):
    sig = [0.5 * math.sin(2.0 * math.pi * f_tone * i / fs) for i in range(N)]
    ve, e = measure_e(sig)
    print(f"  Pure tone {f_tone:5d} Hz @ 0.5: v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 2. EXACT PSYCHOACOUSTIC SPREADING FUNCTION SF(4000 Hz -> f_probe)! ===")
# Fix ch2 = 4000 Hz pure tone @ 0.5 amp; slide tiny MaskBand=[fp..fp+100] from 1500 to 12000 Hz!
sig4k = [0.5 * math.sin(2.0 * math.pi * 4000.0 * i / fs) for i in range(N)]
for fp in (1500, 2000, 2500, 3000, 3500, 3800, 4000, 4200, 4500, 5000, 6000, 7000, 8000, 10000, 12000):
    ve, e = measure_e(sig4k, extra=[("LSM", 1060869, float(fp)), ("LSM", 1060870, float(fp + 100))])
    # Bark scale: z(f) = 13*atan(0.00076*f) + 3.5*atan((f/7500)^2)
    def bark(f): return 13.0*math.atan(0.00076*f) + 3.5*math.atan((f/7500.0)**2)
    dz = bark(fp) - bark(4000.0)
    print(f"  4kHz -> probe [{fp:5d}..{fp+100:5d}] (dBark={dz:+5.2f}): v_eff={ve:.5f}, E_mask={e:6.2f} dB")

print("\n=== 3. Check if spreading slope depends on tone LEVEL (level-dependent upward spread!) ===")
for db in (-40, -30, -20, -10, 0):
    amp = 10.0 ** (db / 20.0) * 0.5
    sig = [amp * math.sin(2.0 * math.pi * 4000.0 * i / fs) for i in range(N)]
    _, e4 = measure_e(sig, extra=[("LSM", 1060869, 4000.0), ("LSM", 1060870, 4100.0)])
    _, e6 = measure_e(sig, extra=[("LSM", 1060869, 6000.0), ("LSM", 1060870, 6100.0)])
    _, e8 = measure_e(sig, extra=[("LSM", 1060869, 8000.0), ("LSM", 1060870, 8100.0)])
    print(f"  4kHz @ {db:+3d} dB: E(4k)={e4:6.2f}, E(6k)={e6:6.2f} (diff={e6-e4:+6.2f}), E(8k)={e8:6.2f} (diff={e8-e4:+6.2f})")
