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

# Test frequencies: pure single-band (450, 600, 900) vs 2-band split (525, 750, 1200) vs PeakOnly 525 Hz!
for mode_name, ov in [("VelOnly", ov_v), ("PeakOnly", [
    ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048590, 0.0), ("LSM", 1048577, 5.0),
])]:
    print(f"\n=== {mode_name} ===")
    for freq, amp in [(450.0, 2.0), (525.0, 2.0), (600.0, 2.0), (750.0, 2.0), (900.0, 2.0)]:
        if mode_name == "VelOnly": amp = 0.5
        x = array('f', [0.0]*(4*N))
        for i in range(N): x[4*i] = amp * math.sin(2.0*math.pi*freq*i/fs)
        y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        g_or = []
        for blk in range(8, 15):
            num = den = 0.0
            for k in range(200, 255):
                t = blk*256 + k
                u = amp * math.sin(2.0*math.pi*freq*(t - 352)/fs)
                num += y[t]*u; den += u*u
            g_or.append(num/den)
        print(f"  f={freq:5.1f}: " + " ".join(f"{v:.5f}" for v in g_or))
