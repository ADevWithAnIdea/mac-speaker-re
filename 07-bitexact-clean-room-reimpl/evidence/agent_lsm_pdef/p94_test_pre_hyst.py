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

data = {}
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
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
    data[cap] = (n_blk, e_or, {"gm": gm, "p40": p40, "p50": p50, "tgm": tgm})

# Test PRE-smoother hysteresis:
#   if v > e_pre: e_pre = v
#   elif v < e_pre - hyst: e_pre = v + hyst (clamped down when v < floor)
# THEN smooth e_pre with MaskAttack (adaptive) / MaskRelease (0.30s)!
print("=== PRE-SMOOTHER HYSTERESIS + ADAPTIVE MaskAttack/MaskRelease ODE ===")
ar = math.exp(-dt / 0.30)
for fname in ["gm", "p40", "p50", "tgm"]:
    for off in [1.0, 2.5, 4.0]:
        for hyst in [0.0, 8.0, 10.0, 12.0]:
            for shift in [0, 1]:
                rmses = []
                for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
                    n_blk, e_or, feats = data[cap]
                    src = feats[fname]
                    e_pre = -100.0
                    env = -100.0
                    preds = []
                    for b in range(n_blk):
                        v = max(-100.0, src[b] + off)
                        if v >= e_pre:
                            e_pre = v
                        elif v < e_pre - hyst:
                            # If v is near silence, release toward v directly; else v + hyst
                            e_pre = (v + hyst) if v > 15.0 else v
                        if e_pre > env:
                            # Adaptive attack: MaskAttack=0.075s, MaskAttackFast=15ms, Range=75dB
                            u = min(1.0, (e_pre - env) / 75.0)
                            rate = (1.0 / 0.075) + u * (1.0 / 0.015 - 1.0 / 0.075)
                            aa = math.exp(-dt * rate)
                            env = aa * env + (1.0 - aa) * e_pre
                        else:
                            env = ar * env + (1.0 - ar) * e_pre
                        preds.append(max(0.0, min(70.0, env)))
                    se = 0.0; cnt = 0
                    for b in range(6, n_blk - 2):
                        p = preds[b - shift]
                        r = max(0.0, min(70.0, e_or[b]))
                        if r > 2.0 or p > 2.0:
                            se += (p - r)**2; cnt += 1
                    rmses.append(math.sqrt(se / max(cnt, 1)))
                avg_r = sum(rmses) / 3.0
                if avg_r < 3.6:
                    print(f"  {fname:4s} off={off:+4.1f} hyst={hyst:4.1f} sh={shift}: avg={avg_r:.2f} dB | sys={rmses[0]:.2f}  speech={rmses[1]:.2f}  music={rmses[2]:.2f}")
