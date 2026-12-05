import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
for rel_ms in [200.0, 50.0, 5.0]:
    ov_v = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
        ("LSM", 1048577, rel_ms),
    ]
    N = 4096
    print(f"\n=== FastReleaseTime = {rel_ms} ms ===")
    for imp in [1951, 1952, 1956, 1960, 1984, 1992, 1996, 2000, 2048]:
        x0 = array('f', [0.0]*(4*N)); x0[imp*4] = 2.0
        xc = array('f', [0.0]*(4*N)); xc[imp*4] = 2.0
        xs = array('f', [0.0]*(4*N)); xs[imp*4] = 2.0
        for i in range(N):
            w = 2.0*math.pi*6000.0*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
        gs = []
        for b in [8, 9]:
            t = b*256 + 240
            w = 2.0*math.pi*6000.0*(t - 352)/fs
            dc = (yc[t] - y0[t]) / 1e-4
            ds = (ys[t] - y0[t]) / 1e-4
            gs.append(dc*math.cos(w) + ds*math.sin(w))
        print(f"  imp={imp} (b9+{imp+352-2304:+3d}): g4[b8]={gs[0]:.5f}  g4[b9]={gs[1]:.5f}")
