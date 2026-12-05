import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1048590, 0.0),
]
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]

# Test our EXACT prediction!
# Put a constant quiet 6000 Hz probe sine (0.01) + single 2.0 impulse at:
#   i_imp = 1900 (i_out = 2252 = blk 8, k=204 -> k_win=44 < 96!)
#   i_imp = 1951 (i_out = 2303 = blk 8, k=255 -> k_win=95 < 96!)
#   i_imp = 1952 (i_out = 2304 = blk 9, k=  0 -> k_win=96 >= 96!)
#   i_imp = 2048 (i_out = 2400 = blk 9, k= 96 -> k_win=192 >= 96!)
# Measure g_or[Band 4] at end of blk 8 (k=240) and end of blk 9 (k=240) and end of blk 10 (k=240)!
N = 4096
print("=== PREDICTION TEST: Does blk 9 release toward 1.0 when i_imp <= 1951 and HOLD g_wf[8] when i_imp >= 1952?! ===")
for mode, ov in [("PeakOnly", ov_pk), ("VelOnly ", ov_v)]:
    print(f"  {mode}:")
    for i_imp in [1900, 1950, 1951, 1952, 1953, 2000, 2048]:
        x = array('f', [0.0]*(4*N))
        for i in range(N): x[4*i] = 0.01 * math.sin(2*math.pi*6000.0*i/fs)
        x[i_imp*4] += 2.0
        # Subtract impulse-only response? Even simpler: demod 6000 Hz at k=180..255 of blk 8, 9, 10!
        # Better: run WITH and WITHOUT the 0.01 6000 Hz probe and subtract! Zero impulse leakage!
        x0 = array('f', [0.0]*(4*N))
        x0[i_imp*4] = 2.0
        y_with = oracle.run_box("LSM", x,  in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        y_only = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        # Probe signal u_probe = 0.01 * sin(2*pi*6000*(i-352)/fs)
        gs = []
        for b in [8, 9, 10]:
            i = b*256 + 241  # sin(2*pi*6000*(i-352)/48000): 6000/48000 = 1/8 -> pick peak sin=1!
            pk = max(range(b*256+230, b*256+256), key=lambda t: abs(math.sin(2*math.pi*6000.0*(t-352)/fs)))
            up = 0.01 * math.sin(2*math.pi*6000.0*(pk-352)/fs)
            gs.append((y_with[pk] - y_only[pk]) / up)
        print(f"    i_imp={i_imp} (out={i_imp+352}, k_win={i_imp-1856:3d}): g[b8]={gs[0]:.6f}  g[b9]={gs[1]:.6f}  g[b10]={gs[2]:.6f}")
