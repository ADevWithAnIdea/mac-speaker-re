import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]
# Use a CONSTANT 1e-3 DC or 6kHz probe? 6kHz has 1/8 period (period 8, peaks at t%8 = 2,6).
# Better: use TWO orthogonal probes (cos 6kHz and sin 6kHz) so we get g4[t] at EVERY SINGLE SAMPLE t!
N = 4096
for imp in [1856, 1920, 1951, 1952, 1984, 2000, 2048]:
    x0 = array('f', [0.0]*(4*N)); x0[imp*4] = 2.0
    xc = array('f', [0.0]*(4*N)); xc[imp*4] = 2.0
    xs = array('f', [0.0]*(4*N)); xs[imp*4] = 2.0
    for i in range(N):
        w = 2.0*math.pi*6000.0*i/fs
        xc[4*i] += 1e-3 * math.cos(w)
        xs[4*i] += 1e-3 * math.sin(w)
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    # Exact g4[t] at every t:
    g = []
    for t in range(N):
        w = 2.0*math.pi*6000.0*(t - 352)/fs
        dc = (yc[t] - y0[t]) / 1e-3
        ds = (ys[t] - y0[t]) / 1e-3
        g.append(dc*math.cos(w) + ds*math.sin(w))
    print(f"\n=== imp={imp} (t_out={imp+352} = b8+{imp+352-2048}) ===")
    for b in [7, 8, 9, 10]:
        vals = [g[b*256 + k] for k in [0, 1, 32, 64, 96, 128, 159, 160, 192, 224, 255]]
        s = " ".join(f"{v:.4f}" for v in vals)
        print(f"  b{b:2d}: {s}")
