import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
N = 4096
base = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]

# 1. Sweep valid SpeakerResponseLookAhead in ms (0.001, 0.3333, 0.6667, 1.0, 1.3333, 2.0, 4.0) on steady 4000 Hz & 521 Hz
print("=== Sweep SpeakerResponseLookAhead (ms) on steady 4000 Hz & 521 Hz ===")
for freq, amp in [(4000.0, 1.0), (521.0, 0.5)]:
    x = array('f', [0.0]*(4*N))
    for i in range(N): x[4*i] = amp * math.sin(2.0*math.pi*freq*i/fs)
    vals = []
    for la_samp in [0, 16, 32, 48, 64, 96, 160, 256]:
        la_ms = max(1e-5, la_samp / 48.0)
        y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                           overrides=base + [("LSM", 1048592, la_ms)])[0::4]
        rms = math.sqrt(sum(y[i]*y[i] for i in range(12*256, 13*256))/256.0) / (amp/math.sqrt(2.0))
        vals.append(f"{la_samp:3d}:{rms:.5f}")
    print(f"  f={freq:6.1f}: " + "  ".join(vals))

# 2. Sweep la_samp = 0, 16, 32, 48, 64 on single impulse 2.0 at i_imp = 1951..2048!
print("\n=== Single impulse 2.0: g4[b9] vs la_samp (0, 16, 32, 48, 64) ===")
imps = [1951, 1952, 1956, 1960, 1968, 1976, 1984, 1992, 1996, 2000, 2016, 2032, 2048]
print("la_s | " + " ".join(f"{imp+352-2304:+6d}" for imp in imps))
for la_samp in [0, 16, 32, 48, 64]:
    la_ms = max(1e-5, la_samp / 48.0)
    ov = base + [("LSM", 1048592, la_ms)]
    row = []
    for imp in imps:
        x0 = array('f', [0.0]*(4*N)); x0[imp*4] = 2.0
        xc = array('f', x0); xs = array('f', x0)
        for i in range(N):
            w = 2.0*math.pi*6000.0*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        t = 9*256 + 240
        w = 2.0*math.pi*6000.0*(t - 352)/fs
        g9 = ((yc[t]-y0[t])*math.cos(w) + (ys[t]-y0[t])*math.sin(w)) / 1e-4
        row.append(f"{g9:6.3f}")
    print(f"{la_samp:4d} | " + " ".join(row))

# 3. Also check when b8 FIRST triggers (imp around 1856) vs la_samp!
print("\n=== Single impulse 2.0: g4[b8] trigger boundary vs la_samp ===")
imps2 = [1855, 1856, 1872, 1888, 1904, 1920, 2096, 2111, 2112, 2128, 2144, 2160]
print("la_s | " + " ".join(f"{imp+352-2048:+6d}" for imp in imps2))
for la_samp in [0, 16, 32, 48, 64]:
    la_ms = max(1e-5, la_samp / 48.0)
    ov = base + [("LSM", 1048592, la_ms)]
    row = []
    for imp in imps2:
        x0 = array('f', [0.0]*(4*N)); x0[imp*4] = 2.0
        xc = array('f', x0); xs = array('f', x0)
        for i in range(N):
            w = 2.0*math.pi*6000.0*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        t = 8*256 + 240
        w = 2.0*math.pi*6000.0*(t - 352)/fs
        g8 = ((yc[t]-y0[t])*math.cos(w) + (ys[t]-y0[t])*math.sin(w)) / 1e-4
        row.append(f"{g8:6.3f}")
    print(f"{la_samp:4d} | " + " ".join(row))
