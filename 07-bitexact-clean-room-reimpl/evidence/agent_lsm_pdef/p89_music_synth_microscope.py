import sys, math, struct, plistlib, ctypes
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

in_cf = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32")
n_tot = 40960  # first 160 blocks (0.85s: covers first snare at blk 100..160!)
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

def get_eor(extra_ov):
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra_ov)[0::4]
    return [(amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0 for b in range(n_blk)]

e_def = get_eor([])
e_fast_rel = get_eor([("LSM", 1060872, 0.01)])
e_fast_atk = get_eor([("LSM", 1060871, 0.005), ("LSM", 1060891, 1.0)])
e_fast_both = get_eor([("LSM", 1060871, 0.001), ("LSM", 1060891, 0.1), ("LSM", 1060872, 0.001)])

print("=== music_synth blk 96..158 (every 2 blocks): gm_bin vs Oracle E_mask ===")
print("  blk   t(s) |  gm_bin   am_bin |  E_def  E_rel01  E_atk005  E_INST(all fast)")
for b in range(96, 158, 2):
    print(f"  {b:3d} {b*256/fs:6.3f} | {gm[b]:7.2f}  {am[b]:7.2f} | {e_def[b]:6.2f}  {e_fast_rel[b]:7.2f}  {e_fast_atk[b]:8.2f}  {e_fast_both[b]:8.2f}")
