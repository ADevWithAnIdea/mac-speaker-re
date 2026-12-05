import sys, math, random, plistlib, struct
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

# Build deterministic 64-tone comb across [3000..10000 Hz] (period = 640 samples -> IDENTICAL every 640-pt frame!)
N2 = 65536
rng = random.Random(42)
comb = [0.0]*N2
for k in range(40, 134):  # 3000 .. 9975 Hz at exact 75 Hz bins (640-pt DFT bins!)
    ph = rng.uniform(0, 2*math.pi)
    w = 2*math.pi*(k*75.0)/fs
    for i in range(N2): comb[i] += math.sin(w*i + ph)
rc = math.sqrt(sum(v*v for v in comb)/N2)
comb = [v / rc for v in comb]

print("=== 1. Deterministic 75-Hz comb step (-60 -> -30 -> -60 dBFS, ZERO frame-to-frame variance!) ===")
g60, g30 = 10.0**(-60.0/20.0), 10.0**(-30.0/20.0)
for label, extra in [
    ("default (Atk=0.075, Rel=0.30, Fast=15, Range=75)", []),
    ("Rel=0.01s", [("LSM", 1060872, 0.01)]),
    ("Atk=0.075, Fast=1, Range=75, Rel=0.10", [("LSM", 1060891, 1.0), ("LSM", 1060872, 0.10)]),
    ("Atk=0.075, Fast=15, Range=75, Rel=0.10", [("LSM", 1060872, 0.10)]),
    ("Atk=0.200, Fast=15, Range=75, Rel=0.10", [("LSM", 1060871, 0.20), ("LSM", 1060872, 0.10)]),
    ("Atk=0.075, Fast=5, Range=75, Rel=0.10", [("LSM", 1060891, 5.0), ("LSM", 1060872, 0.10)]),
    ("Atk=0.075, Fast=15, Range=30, Rel=0.10", [("LSM", 1060892, 30.0), ("LSM", 1060872, 0.10)]),
]:
    x = array('f', [0.0]*(4*N2))
    for i in range(N2):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = (g30 if 16384 <= i < 36864 else g60) * comb[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra)[0::4]
    def em(b):
        return (amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    atk = [f"+{d}:{em(64+d):.2f}" for d in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 70]]
    rel = [f"+{d}:{em(144+d):.2f}" for d in [0, 1, 2, 4, 8, 16, 32, 64, 96]]
    print(f"  {label}:")
    print(f"    ATK (pre={em(60):.2f}): " + " ".join(atk))
    print(f"    REL:                 " + " ".join(rel))

# 2. Check Bark / Zwicker band edges precisely by sweeping MaskBandMax from 3000 to 10000 in 200 Hz steps on flat comb!
print("\n=== 2. Sweep MaskBandMax with MaskBandMin=3000 on flat 75-Hz comb (-30 dBFS) ===")
N1 = 24576
comb1 = comb[:N1]
# Compare flat comb vs single-bin-removed comb!
# Even better: check TweeterResponse DFT vs flat comb in exact 75 Hz bins!
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
ch0d = pl["ChannelData"][0]
tr = struct.unpack("<1024f", ch0d["TweeterResponse"])
tg = ch0d["TweeterGain"]
# Precompute |H_tw(k*75 Hz)|^2 for k = 0..320
H2 = []
for k in range(321):
    f = k * 75.0
    re = sum(tr[n]*math.cos(2*math.pi*f*n/fs) for n in range(1024))
    im = sum(tr[n]*math.sin(2*math.pi*f*n/fs) for n in range(1024))
    H2.append(re*re + im*im)

print("\n=== 3. Check EXACT SPL (dB re 20uPa) of flat 75-Hz comb (-30 dBFS) through TweeterResponse! ===")
# For comb30 (94 tones, each with power = 10^(-3) / 94), bin k has power P_v(k) = (10^-3 / 94) * tg^2 (V^2)
# Acoustic pressure^2 at bin k: P_pa2(k) = P_v(k) * H2[k] (Pa^2)
# SPL_bin(k) = 10*log10(P_pa2(k) / (20e-6)^2)
p_ref2 = (20e-6)**2
p_v_bin = (10.0**(-3.0) / 94.0) * (tg * tg)
spl_bins = [10.0*math.log10(max(p_v_bin * H2[k] / p_ref2, 1e-30)) for k in range(40, 134)]
tot_spl = 10.0*math.log10(sum(p_v_bin * H2[k] for k in range(40, 134)) / p_ref2)
mean_spl_lin = 10.0*math.log10((sum(p_v_bin * H2[k] for k in range(40, 134)) / 94.0) / p_ref2)
mean_spl_db = sum(spl_bins) / len(spl_bins)
print(f"  Comb30 [3..10k] (94 bins): total_SPL={tot_spl:.2f} dB, mean_lin_SPL={mean_spl_lin:.2f} dB, geom_mean_SPL={mean_spl_db:.2f} dB")
# Compare to Oracle E_mask on comb30 across [3..10k], [3..6k], [6..10k], [4..5k], [6..7k]!
for f0, f1 in [(3000, 10000), (3000, 6000), (6000, 10000), (4000, 5000), (6000, 7000), (5000, 5300), (5000, 5500)]:
    x = array('f', [0.0]*(4*N1))
    for i in range(N1):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = g30 * comb1[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + [("LSM", 1060869, float(f0)), ("LSM", 1060870, float(f1))])[0::4]
    e_or = (amp_521(y0, N1-4096, N1) / amp_per_vl - 0.05) * 100.0
    ks = [k for k in range(40, 134) if f0 <= k*75.0 <= f1]
    s_tot = 10.0*math.log10(sum(p_v_bin * H2[k] for k in ks) / p_ref2)
    s_avg = 10.0*math.log10((sum(p_v_bin * H2[k] for k in ks)/len(ks)) / p_ref2)
    s_gm  = sum(10.0*math.log10(p_v_bin * H2[k] / p_ref2) for k in ks) / len(ks)
    print(f"  [{f0:5d}..{f1:5d}] ({len(ks):2d} bins): Oracle={e_or:6.2f} | totSPL={s_tot:6.2f} (d={e_or-s_tot:+6.2f}) | avgSPL={s_avg:6.2f} (d={e_or-s_avg:+6.2f}) | gmSPL={s_gm:6.2f} (d={e_or-s_gm:+6.2f})")
