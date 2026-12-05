import sys, math, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0

# Linear E_mask meter on Ch0 with ME = [-40, 20, 80, 120] and VL = [0.05, 0.35, 0.65] -> 0.005 m/s per dB across [-40, +80] dB!
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05),
    ("LSM", 1058826, 0.35),
    ("LSM", 1058827, 0.65),
    ("LSM", 1058828, -40.0),
    ("LSM", 1058829, 20.0),
    ("LSM", 1058830, 80.0),
    ("LSM", 1058831, 120.0),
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

# Calibrate
N_cal = 12288
x_cal = array('f', [0.0]*(4*N_cal))
for i in range(N_cal): x_cal[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
y0a = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
y0b = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter+[("LSM", 1058825, 0.50), ("LSM", 1058826, 0.50), ("LSM", 1058827, 0.50)])[0::4]
amp_per_vl = (amp_521(y0b, N_cal-4096, N_cal) - amp_521(y0a, N_cal-4096, N_cal)) / 0.45
print(f"Calibration: a(0.05)={amp_521(y0a, N_cal-4096, N_cal):.6f}, a(0.50)={amp_521(y0b, N_cal-4096, N_cal):.6f}, amp_per_vl={amp_per_vl:.6f}")

N = 24576
rng = random.Random(12345)
wn_raw = [rng.gauss(0.0, 1.0) for _ in range(N)]
rms_wn = math.sqrt(sum(v*v for v in wn_raw) / N)
wn_0db = [v / rms_wn for v in wn_raw]

def run_emask(ch2_sig, extra_ov=None):
    x = array('f', [0.0]*(4*len(ch2_sig)))
    for i, s in enumerate(ch2_sig):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = s
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + (extra_ov or []))[0::4]
    a = amp_521(y0, len(ch2_sig)-4096, len(ch2_sig))
    vl = a / amp_per_vl
    return -40.0 + (vl - 0.05) / 0.005

# 1. White noise @ -20 dBFS across different (MaskBandMin, MaskBandMax)
print("=== 1. White Noise @ -20 dBFS vs (MaskBandMin, MaskBandMax) on Ch2 ===")
wn20 = [0.1 * v for v in wn_0db]
for fmin, fmax in [(3000, 10000), (3000, 6000), (6000, 10000), (7000, 10000), (4000, 8000), (2000, 12000), (5000, 5500)]:
    e = run_emask(wn20, [("LSM", 1060869, float(fmin)), ("LSM", 1060870, float(fmax))])
    print(f"  [{fmin:5d}..{fmax:5d} Hz] (BW={fmax-fmin:5d} Hz, log2={math.log2(fmax/fmin):.3f} oct): E_mask = {e:6.2f} dB")

# 2. Single tone @ -20 dBFS across 2..11 kHz (with ME0=-40 so NO 0 dB clamp!)
print("\n=== 2. Single tone @ -20 dBFS (ME0=-40 dB, NO clamp!) ===")
for f in [2000, 2800, 3000, 3200, 3500, 4000, 5000, 6000, 7500, 9000, 9500, 10000, 11000]:
    amp = 0.1 * math.sqrt(2.0)
    sig = [amp * math.sin(2*math.pi*f*i/fs) for i in range(N)]
    e = run_emask(sig)
    print(f"  f={f:5d} Hz: E_mask = {e:6.2f} dB")

# 2b. Fine frequency sweep 4950..5250 Hz in 15 Hz steps (detect exact FFT bin spacing df!)
print("\n=== 2b. Fine single-tone sweep 4950..5250 Hz in 15 Hz steps ===")
for f in range(4950, 5265, 15):
    amp = 0.1 * math.sqrt(2.0)
    sig = [amp * math.sin(2*math.pi*f*i/fs) for i in range(N)]
    e = run_emask(sig)
    print(f"  f={f:6.1f} Hz: E_mask = {e:6.2f} dB")

# 3. White noise (-40 dBFS) + 1 tone at 5000 Hz swept from -50 to 0 dBFS!
print("\n=== 3. WN(-40 dBFS) + 1 tone @ 5000 Hz swept -50..0 dBFS ===")
wn40 = [0.01 * v for v in wn_0db]
e_base = run_emask(wn40)
print(f"  WN(-40) alone: E_mask = {e_base:6.2f} dB")
for tdb in [-50, -40, -35, -30, -25, -20, -15, -10, -5, 0]:
    amp = (10.0**(tdb/20.0)) * math.sqrt(2.0)
    sig = [w + amp * math.sin(2*math.pi*5000.0*i/fs) for i, w in enumerate(wn40)]
    e = run_emask(sig)
    print(f"  WN(-40) + 5kHz({tdb:3d} dBFS): E_mask = {e:6.2f} dB  (delta = {e - e_base:+6.2f} dB)")

# 4. Exact Step Onset & Release ODE on Ch2 WN (-60 dBFS -> -10 dBFS -> -60 dBFS)!
print("\n=== 4. Step Onset & Release ODE (WN -60 -> -10 -> -60 dBFS on ch2) ===")
# Total 1.5s = 72000 samples (281 chunks):
# [0..16384): -60 dBFS (0.34s settle)
# [16384..40960): -10 dBFS (0.51s attack)
# [40960..72000): -60 dBFS (0.65s release)
Nstep = 72000
rng2 = random.Random(999)
wn_s = [rng2.gauss(0.0, 1.0) for _ in range(Nstep)]
r_s = math.sqrt(sum(v*v for v in wn_s) / Nstep)
wn_s = [v / r_s for v in wn_s]

def run_step(label, extra_ov):
    x = array('f', [0.0]*(4*Nstep))
    for i in range(Nstep):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        g = 10.0**(-10.0/20.0) if 16384 <= i < 40960 else 10.0**(-60.0/20.0)
        x[4*i + 2] = g * wn_s[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra_ov)[0::4]
    # Measure E_mask at chunk centers around onset (blk 64 = 16384) and release (blk 160 = 40960)
    def em_blk(b):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        return -40.0 + (a/amp_per_vl - 0.05) / 0.005
    atk_pts = [f"+{db}:{em_blk(64+db):.1f}" for db in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50]]
    rel_pts = [f"+{db}:{em_blk(160+db):.1f}" for db in [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96]]
    print(f"  {label}:")
    print(f"    ATK (blk 64+): " + " ".join(atk_pts))
    print(f"    REL (blk160+): " + " ".join(rel_pts))

run_step("default (Atk=0.075, Rel=0.30, Fast=15, Range=75)", [])
run_step("MaskAttack=0.20", [("LSM", 1060871, 0.20)])
run_step("MaskAttackFast=5", [("LSM", 1060891, 5.0)])
run_step("MaskAttackFast=50", [("LSM", 1060891, 50.0)])
run_step("MaskAttackRange=25", [("LSM", 1060892, 25.0)])
run_step("MaskRelease=0.10", [("LSM", 1060872, 0.10)])
