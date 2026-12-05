import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

# Part A: Trace exact g[n] over 16384 samples when sine starts at n=0 or n=512
n_frames = 16384
dc = 1.0 / 65536.0
x = array.array("f", [0.0]) * (2 * n_frames)
for i in range(n_frames):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x[2*i+1] = dc

for bs in [1, 16, 64, 128, 256, 512]:
    y = oracle.run_box("Norm", x, block_size=bs)
    g = [y[2*i+1] / dc for i in range(n_frames)]
    # find first index where g[i] != g[144]
    first_chg = next((i for i in range(145, n_frames) if g[i] != g[144]), None)
    # find where second derivative changes (kinks / update boundaries!)
    kinks = []
    for i in range(146, min(n_frames, 8192)):
        d1 = g[i] - g[i-1]
        d0 = g[i-1] - g[i-2]
        if abs(d1 - d0) > 1e-6:
            kinks.append((i, g[i], d1, d1 - d0))
    print(f"bs={bs:3d}: first_chg={first_chg}, g[4095]={g[4095]:.9f} ({f2h(g[4095])}), g[8191]={g[8191]:.9f}, n_kinks={len(kinks)}")
    if first_chg:
        for i in range(first_chg - 2, min(first_chg + 15, n_frames)):
            print(f"   n={i:5d}: g={g[i]:.9f} ({f2h(g[i])}) dg={g[i]-g[i-1]:+.9e}")
    if kinks:
        print(f"   first 10 kinks: {[(k[0], round(k[1],6), f'{k[2]:+.3e}') for k in kinks[:10]]}")

# Part B: Check when sine starts at n=0, 10, 100, 500 at bs=64 and bs=512
print("\n=== Varying sine start sample ===")
for start in [0, 10, 100, 480, 512]:
    x2 = array.array("f", [0.0]) * (2 * 8192)
    for i in range(8192):
        x2[2*i] = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= start else 0.0
        x2[2*i+1] = dc
    for bs in [16, 64, 512]:
        y2 = oracle.run_box("Norm", x2, block_size=bs)
        g2 = [y2[2*i+1] / dc for i in range(8192)]
        fc = next((i for i in range(145, 8192) if g2[i] != g2[144]), None)
        print(f"  start={start:3d} bs={bs:3d}: first_chg={fc} (delta={fc - start if fc else None}), g[4095]={g2[4095]:.9f}")
