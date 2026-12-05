import sys, math, struct, plistlib, ctypes, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
dt = 256.0 / fs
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

# 1. Check whether the +9.6 dB release plateau is in E_mask (dB) or V_lim (m/s)!
print("=== 1. Is the +9.6 dB post-step plateau in E_mask (dB) or V_lim (m/s)? ===")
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
x_step = array('f', [0.0]*(4*N2))
for i in range(N2):
    x_step[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
    x_step[4*i + 2] = (g30 if 16384 <= i < 36864 else g60) * comb[i]

for label, vl_slope, vl1, vl2 in [
    ("slope=0.010 m/s/dB (VL=0.05..0.75)", 0.010, 0.40, 0.75),
    ("slope=0.005 m/s/dB (VL=0.05..0.40)", 0.005, 0.225, 0.40),
    ("slope=0.020 m/s/dB (VL=0.05..1.45)", 0.020, 0.75, 1.45),
]:
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048577, 1.0), ("LSM", 1058838, 40.0),
        ("LSM", 1058825, 0.05), ("LSM", 1058826, vl1), ("LSM", 1058827, vl2),
        ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
        ("LSM", 1060871, 0.001), ("LSM", 1060891, 0.1), ("LSM", 1060872, 0.001),
    ]
    y0 = oracle.run_box("LSM", x_step, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    def em(b): return (amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) / vl_slope
    print(f"  {label}: pre={em(60):.2f} dB, hi={em(120):.2f} dB, post={em(220):.2f} dB (post-pre = {em(220)-em(60):+.2f} dB)")

# 2. Check TRUE unconvolved E_mask(t) (FastReleaseTime=1ms!) on ALL 3 real captures vs our TweeterResponse + 640-pt DFT + ODE!
ov_fast = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048577, 1.0), ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.40), ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
]

print("\n=== 2. Fit TweeterResponse + 640-pt DFT + ODE against TRUE E_mask (FastRelease=1ms) on ALL 3 REAL CAPTURES ===")
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    n_tot = (min(len(in_cf)//4, 240000) // 256) * 256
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
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_fast)[0::4]
    e_or = [(amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0 for b in range(n_blk)]

    # Test (a) plain 1-pole ODE (no hyst) vs (b) 1-pole ODE with hysteresis h_db on release vs (c) adaptive attack!
    best = (999.0, "")
    for name, src in [("gm", gm), ("med", med)]:
        for off in [0.0, 2.0, 3.0, 4.0]:
            for hyst in [0.0, 6.0, 9.5]:
                for ta_mode in ["fixed45", "adapt"]:
                    env = -100.0
                    se = 0.0; cnt = 0
                    ar = math.exp(-dt / 0.30)
                    for b in range(4, n_blk):
                        v = src[b] + off
                        if v < -100.0: v = -100.0
                        if v > env:
                            if ta_mode == "fixed45":
                                aa = math.exp(-dt / 0.045)
                            else:
                                delta = v - env
                                u = min(1.0, delta / 75.0)
                                rate = (1.0 / 0.075) + u * (1.0 / 0.015 - 1.0 / 0.075)
                                aa = math.exp(-dt * rate)
                            env = aa * env + (1.0 - aa) * v
                        else:
                            # If hysteresis: target is min(env, v + hyst) when v > -40 else v
                            vt = min(env, v + hyst) if (hyst > 0 and v > -20.0) else v
                            env = ar * env + (1.0 - ar) * vt
                        pred = max(0.0, min(70.0, env))
                        ref = max(0.0, min(70.0, e_or[b]))
                        if ref > 2.0 or pred > 2.0:
                            se += (pred - ref)**2
                            cnt += 1
                    rmse = math.sqrt(se / max(cnt, 1))
                    if rmse < best[0]:
                        best = (rmse, f"{name} off={off:+.1f} hyst={hyst:.1f} {ta_mode}")
    print(f"  {cap:25s}: BEST RMSE = {best[0]:.2f} dB  ({best[1]})")
    # Also print baseline no-hyst gm off=+2.5 adapt
    for hyst_t in [0.0, 9.5]:
        env = -100.0; se = 0.0; cnt = 0; ar = math.exp(-dt / 0.30)
        for b in range(4, n_blk):
            v = max(-100.0, gm[b] + 2.5)
            if v > env:
                u = min(1.0, (v - env) / 75.0)
                rate = (1.0 / 0.075) + u * (1.0 / 0.015 - 1.0 / 0.075)
                aa = math.exp(-dt * rate)
                env = aa * env + (1.0 - aa) * v
            else:
                vt = min(env, v + hyst_t) if (hyst_t > 0 and v > -20.0) else v
                env = ar * env + (1.0 - ar) * vt
            pred = max(0.0, min(70.0, env)); ref = max(0.0, min(70.0, e_or[b]))
            if ref > 2.0 or pred > 2.0:
                se += (pred - ref)**2; cnt += 1
        print(f"     gm off=+2.5 adapt hyst={hyst_t:.1f}: RMSE = {math.sqrt(se/max(cnt,1)):.2f} dB")
