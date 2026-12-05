import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048590, 0.0), ("LSM", 1048577, 5.0),
]
N = 4096

def run_test(title, ov, make_sig):
    print(f"\n=== {title} ===")
    for imp in [1951, 1952, 1956, 1960, 1968, 1976, 1984, 1992, 1996, 2000, 2016, 2048]:
        x0 = make_sig(imp)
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

# 1. PeakOnly with impulse 2.0
def mk_imp(imp):
    x = array('f', [0.0]*(4*N)); x[imp*4] = 2.0; return x

# 2. VelOnly with pure 6000 Hz 2-sample dipole [+3, -3] (zero DC/lowband energy -> pure Band 4!)
def mk_hf(imp):
    x = array('f', [0.0]*(4*N))
    # 8-sample windowed 6000 Hz burst centered at imp
    for k in range(-4, 5):
        win = 0.5*(1.0 + math.cos(math.pi*k/4.0))
        x[(imp+k)*4] = 8.0 * win * math.cos(2.0*math.pi*6000.0*k/fs)
    return x

run_test("PeakOnly impulse 2.0 (FastRel=5ms)", ov_pk, mk_imp)
run_test("VelOnly PURE BAND-4 6kHz burst (FastRel=5ms)", ov_v, mk_hf)
