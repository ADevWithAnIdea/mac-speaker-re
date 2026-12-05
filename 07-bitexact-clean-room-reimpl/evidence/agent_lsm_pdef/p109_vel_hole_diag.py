import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
N = 4096

def test_sweep(title, ov, amp=8.0, imps=None):
    if imps is None:
        imps = [1950, 1951, 1952, 1954, 1956, 1958, 1960, 1964, 1968, 1972, 1976, 1980, 1984, 1988, 1992, 1996, 2000, 2004, 2016]
    print(f"\n=== {title} ===")
    for imp in imps:
        x0 = array('f', [0.0]*(4*N))
        for k in range(-4, 5):
            win = 0.5*(1.0 + math.cos(math.pi*k/4.0))
            x0[(imp+k)*4] = amp * win * math.cos(2.0*math.pi*6000.0*k/fs)
        xc = array('f', x0); xs = array('f', x0)
        for i in range(N):
            w = 2.0*math.pi*6000.0*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        gs = []
        for b in [8, 9]:
            t = b*256 + 240
            w = 2.0*math.pi*6000.0*(t - 352)/fs
            dc = (yc[t] - y0[t]) / 1e-4
            ds = (ys[t] - y0[t]) / 1e-4
            gs.append(dc*math.cos(w) + ds*math.sin(w))
        print(f"  imp={imp} (b9+{imp+352-2304:+3d}): g4[b8]={gs[0]:.5f}  g4[b9]={gs[1]:.5f}")

base = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
test_sweep("amp=8.0, LA=32 (default)", base, amp=8.0)
test_sweep("amp=80.0 (10x!), LA=32", base, amp=80.0, imps=[1951, 1952, 1956, 1968, 1976, 1984, 1996, 2000])
test_sweep("amp=8.0, LA=64", base + [("LSM", 1048592, 64.0)], amp=8.0, imps=[1951, 1952, 1956, 1968, 1976, 1984, 1996, 2000])
test_sweep("amp=8.0, LA=0", base + [("LSM", 1048592, 0.0)], amp=8.0, imps=[1951, 1952, 1956, 1968, 1976, 1984, 1996, 2000])
