import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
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

# 1. Pinpoint EXACT chunk boundary of PeakOnly and VelOnly!
# Output impulse at i_out = i_imp + 352.
# For blk 8 (output 2048..2303), blk 8 ramp finishes at i_out = 2048+160 = 2208 -> i_imp = 2208 - 352 = 1856!
# Sweep i_imp around 1856 (1850..1862) AND around 1888 (1882..1894) AND around 2112 (2106..2118)!
print("=== 1. Exact chunk-trigger boundary of PeakOnly vs VelOnly (i_imp sweep) ===")
for name, center in [("near 1856 (out=2208=b8+160)", 1856), ("near 1888 (out=2240=b8+192)", 1888), ("near 2112 (out=2464=b9+160)", 2112)]:
    print(f"  {name}:")
    for mode, ov in [("PeakOnly", ov_pk), ("VelOnly ", ov_v)]:
        res = []
        for i_imp in range(center - 4, center + 5):
            xi = array('f', [0.0]*(4*4096))
            xi[i_imp*4] = 2.0
            yu = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
            yo = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
            # Check which block had the attack ramp (g < 0.99 at end of block or peak reduction)!
            # Peak of impulse is at i_out = i_imp + 352; check block of i_out - 160!
            fb = -1
            for b in range(5, 13):
                if max(abs(yo[i]-yu[i]) for i in range(b*256, (b+1)*256)) > 1e-4:
                    fb = b; break
            res.append(f"{i_imp}:b{fb}")
        print(f"    {mode}: " + " ".join(res))

# 2. Check the EXACT release target g_floor on 4000 Hz VelOnly (blk 16..21)!
# Remember: g_or[b16..21] = 0.145341, 0.146032, 0.144569, 0.145341, 0.146032, 0.144569!
# Print g_or(k) = yo[i]/yu[i] INSIDE blk 18, 19, 20 at k = 0, 32, 64, 96, 128, 160, 192, 224, 252!
print("\n=== 2. Intra-block gain g_or(k) on 4000 Hz VelOnly (blk 18, 19, 20) ===")
N = 8192
x4k = array('f', [0.0]*(4*N))
for i in range(512, N):
    env = min(1.0, (i - 512) / 500.0)
    x4k[4*i] = env * 2.5 * math.sin(2*math.pi*4000.0*(i - 512)/fs)
yu = oracle.run_box("LSM", x4k, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
yo = oracle.run_box("LSM", x4k, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
for blk in [18, 19, 20]:
    i0 = blk*256
    pts = []
    for k0 in [0, 32, 64, 96, 128, 160, 192, 224, 248]:
        # pick sample in [k0..k0+5] with largest |yu|
        bk = max(range(k0, min(256, k0+6)), key=lambda k: abs(yu[i0+k]))
        pts.append(f"k={bk:3d}:{yo[i0+bk]/yu[i0+bk]:.6f}")
    print(f"  blk {blk}: " + " ".join(pts))

# 3. Also check 4000 Hz VelOnly with FastReleaseTime = 50, 200, 1000 ms AND VelocityReleaseTime = 50, 500, 2000 ms!
print("\n=== 3. Which ReleaseTime param controls 4000 Hz blk 18 -> 19 -> 20 release? ===")
for label, ov_r in [
    ("default (FastRel=200, VelRel=500)", []),
    ("FastRel=50ms",  [("LSM", 1048577, 50.0)]),
    ("FastRel=1000ms",[("LSM", 1048577, 1000.0)]),
    ("VelRel=50ms",   [("LSM", 1048600, 50.0)]),
    ("VelRel=2000ms", [("LSM", 1048600, 2000.0)]),
]:
    yo_r = oracle.run_box("LSM", x4k, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                          overrides=ov_v + ov_r)[0::4]
    gs = []
    for blk in [18, 19, 20, 21]:
        i0 = blk*256
        pk = max(range(i0+160, i0+256), key=lambda i: abs(yu[i]))
        gs.append(yo_r[pk]/yu[pk])
    print(f"  {label:36s}: b18={gs[0]:.6f}  b19={gs[1]:.6f}  b20={gs[2]:.6f}  b21={gs[3]:.6f}")
