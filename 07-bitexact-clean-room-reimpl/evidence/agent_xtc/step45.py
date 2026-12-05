"""Step 45:
1. Measure oracle[blk*512 + 10] and oracle[blk*512 + i] / ours[i] across blk=20..30!
   FIND OUT WHY blk20 == blk30 != blk21 != blk22!!
2. Also check DC=1.0 steady-state output across frames 10240..20480 (blk=20..39)!!
   If there is a periodic gain/ramp/modulation of 1e-7, DC=1.0 will expose it at 1000x clarity!!
"""
import array
import ctypes
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

N = 20480
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]

# TEST 1: DC = 1.0 across ALL 40 blocks (0..20479)!!
print("=== TEST 1: DC = 1.0 on L (R=0) with Mix=0%, Tukey=0 ===")
dc_in = array.array("f", [0.0]) * (N * 2)
for i in range(N): dc_in[2*i] = 1.0
for _ in range(5):
    L, R = oracle.deinterleave(oracle.run_box("XTC", dc_in, in_ch=2, block_size=512, overrides=ov), 2)
    if max(abs(v) for v in R[10240:]) == 0.0:
        break

# Print unique values and block-by-block stats for blk=18..39!
for b in range(18, 40):
    seg = L[b*512:(b+1)*512]
    mn, mx = min(seg), max(seg)
    v0, v256, v511 = seg[0], seg[256], seg[511]
    u0 = struct.unpack("<I", struct.pack("<f", v0))[0]
    u511 = struct.unpack("<I", struct.pack("<f", v511))[0]
    print(f"  blk={b:2d} [{b*512:5d}..{(b+1)*512-1:5d}]: v[0]={v0:.9f}(0x{u0:08x}) v[256]={v256:.9f} v[511]={v511:.9f}(0x{u511:08x}) min={mn:.9f} max={mx:.9f}")

# Also test DC = 1.0 on STOCK AID37 (no overrides!) for blk=18..39!
print("\n=== TEST 2: DC = 1.0 on STOCK AID37 (no overrides!) ===")
L_def, R_def = oracle.deinterleave(oracle.run_box("XTC", dc_in, in_ch=2, block_size=512), 2)
for b in range(18, 35):
    seg = L_def[b*512:(b+1)*512]
    print(f"  blk={b:2d}: v[0]={seg[0]:.9f} v[256]={seg[256]:.9f} v[511]={seg[511]:.9f} span={max(seg)-min(seg):.2e}")

# TEST 3: Impulse at blk=20..30 (peak value and full equality matrix)!
print("\n=== TEST 3: Impulse at blk=20..30 (Mix=0%, Tukey=0) ===")
segs = {}
for b in range(20, 31):
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[b * 512 * 2] = 1.0
        L_i, R_i = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R_i[b*512:(b+1)*512]) == 0.0:
            segs[b] = L_i[b*512:(b+1)*512]
            break
for b in range(20, 31):
    eq20 = sum(1 for a, c in zip(segs[20], segs[b]) if a == c)
    eq21 = sum(1 for a, c in zip(segs[21], segs[b]) if a == c)
    print(f"  blk={b:2d}: peak={segs[b][10]:.9f} (0x{struct.unpack('<I', struct.pack('<f', segs[b][10]))[0]:08x}) | ==blk20: {eq20:3d}/512 | ==blk21: {eq21:3d}/512")

# TEST 4: Also check gd = 44..50% at 2ms to see EXACT onset of the 3.8e-6 sinc!
print("\n=== TEST 4: Group delay 42..50% at 2ms ===")
for gd in [42.0, 44.0, 46.0, 47.0, 48.0, 49.0, 49.5, 49.9, 50.0]:
    ov_g = ov + [("XTC", 14, gd)]
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[30 * 512 * 2] = 1.0
        L_g, R_g = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov_g), 2)
        if max(abs(v) for v in R_g[30*512:31*512]) == 0.0:
            break
    seg = L_g[30*512:30*512+95]
    pk = max(range(95), key=lambda i: abs(seg[i]))
    print(f"  gd={gd:5.1f}% -> pk={pk:2d} val={seg[pk]:.9f} h[pk-1]={seg[pk-1]:+.3e} h[pk+1]={seg[pk+1]:+.3e}")
