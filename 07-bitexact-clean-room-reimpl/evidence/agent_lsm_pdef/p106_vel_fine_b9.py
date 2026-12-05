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
# Check fine grid of imp around 1950..2020 AND check Band 2 (600 Hz) + Band 4 (6000 Hz) on b8 and b9!
N = 4096
print("imp   b9+r   g4[b8]   g4[b9]   g2[b8]   g2[b9]")
for imp in [1948, 1951, 1952, 1956, 1960, 1968, 1976, 1980, 1983, 1984, 1985, 1988, 1992, 1996, 2000, 2008, 2016]:
    x0 = array('f', [0.0]*(4*N)); x0[imp*4] = 2.0
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    res = []
    for freq in [6000.0, 600.0]:
        xc = array('f', [0.0]*(4*N)); xc[imp*4] = 2.0
        xs = array('f', [0.0]*(4*N)); xs[imp*4] = 2.0
        for i in range(N):
            w = 2.0*math.pi*freq*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        for b in [8, 9]:
            t = b*256 + 240
            w = 2.0*math.pi*freq*(t - 352)/fs
            dc = (yc[t] - y0[t]) / 1e-4
            ds = (ys[t] - y0[t]) / 1e-4
            res.append(dc*math.cos(w) + ds*math.sin(w))
    print(f"{imp:4d}  {imp+352-2304:+4d}  {res[0]:.5f}  {res[1]:.5f}  {res[2]:.5f}  {res[3]:.5f}")
