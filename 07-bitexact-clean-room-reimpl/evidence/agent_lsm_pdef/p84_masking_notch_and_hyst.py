import sys, math, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0

ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.40), ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
]

def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)

amp_per_vl = 0.429961

# 1. Solve the 30.26 -> 39.12 dB mystery!
# Compare (a) constant -60 dBFS WN for 3.0s (no step!)
#         (b) -60 -> -30 -> -60 dBFS (step at 0.34s..0.85s)
#         (c) constant -30 dBFS for 0.85s then -60 dBFS for 2.15s
#         (d) constant -60 dBFS with MaskAttack=0.005s, MaskAttackFast=1
print("=== 1. Solve the 30.26 -> 39.12 dB mystery (3.0s = 144000 samples) ===")
Nlong = 144000
rng = random.Random(555)
wn = [rng.gauss(0.0, 1.0) for _ in range(Nlong)]
r = math.sqrt(sum(v*v for v in wn) / Nlong)
wn = [v / r for v in wn]

def run_trace(label, gain_fn, extra_ov=None):
    x = array('f', [0.0]*(4*Nlong))
    for i in range(Nlong):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = gain_fn(i) * wn[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + (extra_ov or []))[0::4]
    def em_b(b):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        return (a/amp_per_vl - 0.05) * 100.0
    pts = [f"t={b*5.33/1000:.2f}s:{em_b(b):.2f}" for b in [10, 30, 60, 100, 150, 200, 300, 400, 540]]
    print(f"  {label:30s}: " + "  ".join(pts))

g60 = 10.0**(-60.0/20.0)
g30 = 10.0**(-30.0/20.0)
run_trace("const -60 dBFS (default)", lambda i: g60)
run_trace("const -60 dBFS (Atk=0.005)", lambda i: g60, [("LSM", 1060871, 0.005), ("LSM", 1060891, 1.0)])
run_trace("-60 -> -30 -> -60 (Rel=0.01)", lambda i: g30 if 16384 <= i < 40960 else g60, [("LSM", 1060872, 0.01)])
run_trace("const -30 dBFS (default)", lambda i: g30)
run_trace("const -30 dBFS (Atk=0.005)", lambda i: g30, [("LSM", 1060871, 0.005), ("LSM", 1060891, 1.0)])

# 2. Check W_mask(f) on Ch2 -> Ch0 vs Ch3 -> Ch1, AND check if Band-Limited Noise (NOT MaskBandMin/Max!) shows the 4.2 kHz dip!
print("\n=== 2. Check if 4.2 kHz dip is in MaskBandMin/Max OR in the audio signal itself! ===")
# Method A: fixed MaskBandMin=2000, MaskBandMax=10000, drive ch2 with 20-tone 500Hz-wide bands!
N = 24576
def make_band_tones(f0, f1, rms_db=-30.0):
    K = 15
    r2 = random.Random(101)
    amp = 10.0**(rms_db/20.0) * math.sqrt(2.0 / K)
    sig = [0.0]*N
    for j in range(K):
        f = f0 + (f1 - f0) * (j + 0.5) / K
        ph = r2.uniform(0, 2*math.pi)
        w = 2*math.pi*f/fs
        for i in range(N): sig[i] += amp * math.sin(w*i + ph)
    return sig

print("  Method A: FIXED MaskBand=[2000..10000], narrow 500Hz 15-tone signal swept across f:")
for f0 in [2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 8000, 9000]:
    sig = make_band_tones(f0, f0+500, -30.0)
    x = array('f', [0.0]*(4*N))
    for i, s in enumerate(sig):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = s
    # Set MaskBandMin=f0, MaskBandMax=f0+500 so it's matched to the signal band
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + [("LSM", 1060869, float(f0)), ("LSM", 1060870, float(f0+500))])[0::4]
    a = amp_521(y0, N-4096, N)
    e = (a/amp_per_vl - 0.05) * 100.0
    print(f"    [{f0:4d}..{f0+500:4d} Hz] (matched MaskBand): E_mask = {e:6.2f} dB")

# Method B: Also test Ch3 -> Ch1 at [2.5-3k], [4-4.5k], [6-6.5k] with matched MaskBand!
print("\n  Method B: Check Ch3 -> Ch1 (SystemNumber=1) at [2.5-3k], [4-4.5k], [6-6.5k]:")
ov_ch1 = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1059862, 40.0), # Ch1 MaxVelAtten
    ("LSM", 1059849, 0.05), ("LSM", 1059850, 0.40), ("LSM", 1059851, 0.75),
    ("LSM", 1059852, 0.0),  ("LSM", 1059853, 35.0), ("LSM", 1059854, 70.0), ("LSM", 1059855, 120.0),
]
for f0 in [2500, 4000, 6000]:
    sig = make_band_tones(f0, f0+500, -30.0)
    x = array('f', [0.0]*(4*N))
    for i, s in enumerate(sig):
        x[4*i + 1] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 3] = s
    y1 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_ch1 + [("LSM", 1061893, float(f0)), ("LSM", 1061894, float(f0+500))])[1::4]
    a = amp_521(y1, N-4096, N)
    e = (a/amp_per_vl - 0.05) * 100.0
    print(f"    Ch3->Ch1 [{f0:4d}..{f0+500:4d} Hz]: E_mask = {e:6.2f} dB")
