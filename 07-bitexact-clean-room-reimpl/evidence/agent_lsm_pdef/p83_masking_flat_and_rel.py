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

amp_per_vl = 0.429961  # verified to 4 digits in p82

def run_emask(ch2_sig, extra_ov=None):
    N = len(ch2_sig)
    x = array('f', [0.0]*(4*N))
    for i, s in enumerate(ch2_sig):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = s
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + (extra_ov or []))[0::4]
    a = amp_521(y0, N-4096, N)
    return (a / amp_per_vl - 0.05) * 100.0

# 1. Flat deterministic multi-tone comb (every 75 Hz from 750 Hz to 14000 Hz, random phases, -30 dBFS total RMS)
N = 24576
rng = random.Random(777)
comb = [0.0]*N
n_tones = 0
for k in range(10, 190):  # 750 Hz .. 14175 Hz at exact 75 Hz bins!
    f = k * 75.0
    ph = rng.uniform(0, 2*math.pi)
    w = 2*math.pi*f/fs
    for i in range(N):
        comb[i] += math.sin(w*i + ph)
    n_tones += 1
rms_c = math.sqrt(sum(v*v for v in comb) / N)
comb30 = [v / rms_c * 10.0**(-30.0/20.0) for v in comb]

print("=== 1. Flat 75-Hz comb (-30 dBFS) vs [f..f+500 Hz] (NO random noise variance!) ===")
for f0 in [1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 8000, 9000, 10000, 12000]:
    e = run_emask(comb30, [("LSM", 1060869, float(f0)), ("LSM", 1060870, float(f0+500))])
    print(f"  [{f0:5d}..{f0+500:5d} Hz]: E_mask = {e:6.2f} dB")

# 2. Check if the 2.7k peak / 4.2k dip depends on Ch2 TS params OR Ch2/Ch0 speaker model!
print("\n=== 2. Does [2500..3000] vs [4000..4500] depend on Ch2 TS params (bank 13) or Ch0 TS params (bank 12)? ===")
for label, ov_extra in [
    ("default", []),
    ("Ch2 Kms x4 (f0 x2)", [("LSM", 13319, 8875.0*4.0)]),
    ("Ch2 EnableRes1=0", [("LSM", 13314, 0.0)]),
    ("Ch2 Bl x2", [("LSM", 13316, 0.426)]),
    ("Ch0 Kms x4", [("LSM", 12295, 1986.0*4.0)]),
]:
    e25 = run_emask(comb30, [("LSM", 1060869, 2500.0), ("LSM", 1060870, 3000.0)] + ov_extra)
    e40 = run_emask(comb30, [("LSM", 1060869, 4000.0), ("LSM", 1060870, 4500.0)] + ov_extra)
    e60 = run_emask(comb30, [("LSM", 1060869, 6000.0), ("LSM", 1060870, 6500.0)] + ov_extra)
    print(f"  {label:22s}: [2.5-3k]={e25:6.2f}  [4-4.5k]={e40:6.2f}  [6-6.5k]={e60:6.2f}  diff(2.7-4.2)={e25-e40:+6.2f}")

# 3. Check the +9.6 dB release mystery! Run 3 seconds with MaskRelease = 0.01s and 0.10s and 0.30s!
print("\n=== 3. Long Release test (3.0s = 144000 samples): -60 -> -30 -> -60 dBFS ===")
Nlong = 144000
rng3 = random.Random(555)
wn_l = [rng3.gauss(0.0, 1.0) for _ in range(Nlong)]
r_l = math.sqrt(sum(v*v for v in wn_l) / Nlong)
wn_l = [v / r_l for v in wn_l]

for rel_s in [0.01, 0.10, 0.30]:
    x = array('f', [0.0]*(4*Nlong))
    g_lo = 10.0**(-60.0/20.0)
    g_hi = 10.0**(-30.0/20.0)
    for i in range(Nlong):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = (g_hi if 16384 <= i < 40960 else g_lo) * wn_l[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + [("LSM", 1060872, rel_s)])[0::4]
    def em_b(b):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        return (a/amp_per_vl - 0.05) * 100.0
    pts = [f"+{db}({db*5.33:.0f}ms):{em_b(160+db):.2f}" for db in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 380]]
    print(f"  MaskRelease={rel_s:.2f}s (pre={em_b(60):.2f}): " + "  ".join(pts))

# 4. Also check STEP DOWN to EXACT ZERO (-inf dBFS): -30 dBFS -> 0.0!
print("\n=== 4. Step down to EXACT SILENCE (0.0): -30 dBFS -> 0.0 (MaskRelease = 0.10s and 0.30s) ===")
for rel_s in [0.05, 0.10, 0.30]:
    x = array('f', [0.0]*(4*Nlong))
    g_hi = 10.0**(-30.0/20.0)
    for i in range(Nlong):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = g_hi * wn_l[i] if i < 40960 else 0.0
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + [("LSM", 1060872, rel_s)])[0::4]
    def em_b(b):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        return (a/amp_per_vl - 0.05) * 100.0
    pts = [f"+{db}({db*5.33:.0f}ms):{em_b(160+db):.2f}" for db in [0, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192]]
    print(f"  MaskRelease={rel_s:.2f}s -> 0.0: " + "  ".join(pts))
