import sys, math, struct, plistlib, ctypes
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
dt = 256.0 / fs
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
tr_arr = (ctypes.c_float * 1024)(*tr0)
lib = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_pdef/libmask_conv.dylib")

ov_fast = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048577, 1.0), ("LSM", 1058838, 40.0),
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
amp_per_vl = 0.430272

in_cf = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32")
n_tot = (min(len(in_cf)//4, 240000) // 256) * 256
n_blk = n_tot // 256
ch2 = (ctypes.c_float * n_tot)(*[in_cf[4*i + 2] for i in range(n_tot)])
gm = (ctypes.c_double * n_blk)()
p25 = (ctypes.c_double * n_blk)()
p40 = (ctypes.c_double * n_blk)()
p50 = (ctypes.c_double * n_blk)()
tgm = (ctypes.c_double * n_blk)()
am = (ctypes.c_double * n_blk)()
lib.analyze_conv_640(ch2, n_tot, tr_arr, ctypes.c_float(tg0), 40, 133, gm, p25, p40, p50, tgm, am, n_blk)

x = array('f', [0.0]*(4*n_tot))
for i in range(n_tot):
    x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
    x[4*i + 2] = in_cf[4*i + 2]
y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_fast)[0::4]
e_or = [(amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0 for b in range(n_blk)]

ar = math.exp(-dt / 0.30)
env = -100.0
preds = []
for b in range(n_blk):
    v = max(-100.0, tgm[b] + 4.0)
    if v > env:
        u = min(1.0, (v - env) / 75.0)
        rate = (1.0 / 0.075) + u * (1.0 / 0.015 - 1.0 / 0.075)
        aa = math.exp(-dt * rate)
        env = aa * env + (1.0 - aa) * v
    else:
        vt = min(env, v + 9.5) if v > 10.0 else v
        env = ar * env + (1.0 - ar) * vt
    preds.append(max(0.0, min(70.0, env)))

# Print music_synth blk 90..170 every 4 blocks + blk 470..560 every 4 blocks!
print("=== music_synth blk 92..168 ===")
for b in range(92, 170, 4):
    print(f"  b={b:3d}: tgm+4={tgm[b]+4:6.1f}  am={am[b]:6.1f} | E_or={e_or[b]:5.1f}  pred={preds[b]:5.1f}  err={preds[b]-e_or[b]:+5.1f}")
print("\n=== music_synth blk 476..556 ===")
for b in range(476, 558, 4):
    print(f"  b={b:3d}: tgm+4={tgm[b]+4:6.1f}  am={am[b]:6.1f} | E_or={e_or[b]:5.1f}  pred={preds[b]:5.1f}  err={preds[b]-e_or[b]:+5.1f}")
# Check lag correlation (shift preds by -2..+2 blocks!)
for shift in [-2, -1, 0, 1, 2]:
    se = 0.0; cnt = 0
    for b in range(6, n_blk - 4):
        p = preds[b + shift]
        r = max(0.0, min(70.0, e_or[b]))
        if r > 2.0 or p > 2.0:
            se += (p - r)**2; cnt += 1
    print(f"  shift={shift:+d} blks: RMSE={math.sqrt(se/cnt):.2f} dB")
