import sys, math, struct, plistlib, ctypes, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
lib = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_pdef/libmask640.dylib")

pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
H2_640 = []
for k in range(321):
    f = k * 75.0
    re = sum(tr0[n]*math.cos(2*math.pi*f*n/fs) for n in range(1024))
    im = sum(tr0[n]*math.sin(2*math.pi*f*n/fs) for n in range(1024))
    H2_640.append(re*re + im*im)
h2_arr = (ctypes.c_float * 321)(*H2_640)

# SET FastReleaseTime = 1.0 ms (tau = 0.22 ms -> INSTANTANEOUS ch0 tracking on BOTH attack AND release!!)
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048577, 1.0),   # FastReleaseTime = 1.0 ms!!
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

# Re-calibrate amp_per_vl with FastReleaseTime = 1.0 ms!
N_cal = 8192
x_cal = array('f', [0.0]*(4*N_cal))
for i in range(N_cal): x_cal[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
y0a = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
y0b = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_meter+[("LSM", 1058825, 0.40)])[0::4]
amp_per_vl = (amp_521(y0b, 4096, 8192) - amp_521(y0a, 4096, 8192)) / 0.35
print(f"Fast-meter calibration: amp_per_vl = {amp_per_vl:.6f}")

# 1. Re-run deterministic 75-Hz comb step (-60 -> -30 -> -60 dBFS) with INSTANT ch0 meter!
N2 = 65536
rng = random.Random(42)
comb = [0.0]*N2
for k in range(40, 134):
    ph = rng.uniform(0, 2*math.pi)
    w = 2*math.pi*(k*75.0)/fs
    for i in range(N2): comb[i] += math.sin(w*i + ph)
rc = math.sqrt(sum(v*v for v in comb)/N2)
comb = [v / rc for v in comb]
g60, g30 = 10.0**(-60.0/20.0), 10.0**(-30.0/20.0)

print("\n=== 1. TRUE UNCONVOLVED MaskAttack & MaskRelease ODE (FastReleaseTime=1ms!) ===")
for label, extra in [
    ("default (Atk=0.075, Rel=0.30, Fast=15, Rng=75)", []),
    ("Atk=0.200, Fast=15, Rng=75", [("LSM", 1060871, 0.20)]),
    ("Atk=0.075, Fast=1, Rng=75",  [("LSM", 1060891, 1.0)]),
    ("Atk=0.075, Fast=5, Rng=75",  [("LSM", 1060891, 5.0)]),
    ("Atk=0.075, Fast=50, Rng=75", [("LSM", 1060891, 50.0)]),
    ("Atk=0.075, Fast=15, Rng=30", [("LSM", 1060892, 30.0)]),
    ("ALL FAST (Atk=0.001, Fast=0.1, Rel=0.001)", [("LSM", 1060871, 0.001), ("LSM", 1060891, 0.1), ("LSM", 1060872, 0.001)]),
]:
    x = array('f', [0.0]*(4*N2))
    for i in range(N2):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = (g30 if 16384 <= i < 36864 else g60) * comb[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra)[0::4]
    def em(b): return (amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    atk = [f"+{d}:{em(64+d):.2f}" for d in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]]
    rel = [f"+{d}:{em(144+d):.2f}" for d in [0, 1, 2, 4, 8, 16, 32, 64]]
    print(f"  {label}:")
    print(f"    ATK (pre={em(60):.2f}): " + " ".join(atk))
    print(f"    REL:                 " + " ".join(rel))

# 2. Re-run music_synth blk 94..158 with INSTANT ch0 meter!
in_cf = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32")
n_tot = 40960
n_blk = n_tot // 256
ch2 = (ctypes.c_float * n_tot)(*[in_cf[4*i + 2] for i in range(n_tot)])
gm = (ctypes.c_double * n_blk)()
am = (ctypes.c_double * n_blk)()
med = (ctypes.c_double * n_blk)()
lib.analyze_640(ch2, n_tot, h2_arr, ctypes.c_float(tg0), 40, 133, gm, am, med, n_blk)
x = array('f', [0.0]*(4*n_tot))
for i in range(n_tot):
    x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
    x[4*i + 2] = in_cf[4*i + 2]
y_def = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
y_ins = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                       overrides=ov_meter + [("LSM", 1060871, 0.001), ("LSM", 1060891, 0.1), ("LSM", 1060872, 0.001)])[0::4]

print("\n=== 2. music_synth blk 94..156 with TRUE INSTANT METER (FastReleaseTime=1ms!) ===")
print("  blk   t(s) |  gm_bin   am_bin |  E_def   E_INST   (E_INST - gm_bin)")
for b in range(94, 158, 2):
    ed = (amp_521(y_def, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    ei = (amp_521(y_ins, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    print(f"  {b:3d} {b*256/fs:6.3f} | {gm[b]:7.2f}  {am[b]:7.2f} | {ed:6.2f}   {ei:6.2f}   ({ei - gm[b]:+6.2f})")
