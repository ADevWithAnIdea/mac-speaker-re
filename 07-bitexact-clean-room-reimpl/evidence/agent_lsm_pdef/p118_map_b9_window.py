import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
N = 4096
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]

# Slide a 24-sample Hann-windowed 6000 Hz burst (PURE Band 4, zero DC/521Hz!) across b9 + r for r = -16 .. +460!
print("=== Pure 6000 Hz 24-sample Hann burst: map exact g4[b8], g4[b9], g4[b10] vs center r = t_out - b9*256 ===")
for r in [-32, -16, -8, 0, 8, 16, 24, 32, 40, 48, 64, 96, 128, 152, 160, 168, 192, 256, 352, 400, 416, 432, 448, 464]:
    ic = 9*256 + r - 352
    x0 = array('f', [0.0]*(4*N))
    for k in range(-12, 13):
        w = 0.5*(1.0 + math.cos(math.pi*k/12.0))
        x0[(ic+k)*4] = 8.0 * w * math.sin(2.0*math.pi*6000.0*k/fs)
    xc = array('f', x0); xs = array('f', x0)
    for i in range(N):
        w = 2.0*math.pi*6000.0*i/fs
        xc[4*i] += 1e-4 * math.cos(w)
        xs[4*i] += 1e-4 * math.sin(w)
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    gs = []
    for b in [8, 9, 10]:
        t = b*256 + 240
        w = 2.0*math.pi*6000.0*(t - 352)/fs
        gs.append(((yc[t]-y0[t])*math.cos(w) + (ys[t]-y0[t])*math.sin(w)) / 1e-4)
    print(f"  r={r:+4d}: g[b8]={gs[0]:.5f}  g[b9]={gs[1]:.5f}  g[b10]={gs[2]:.5f}")
