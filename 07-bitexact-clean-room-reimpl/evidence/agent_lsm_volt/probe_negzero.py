import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def fbits(x):
    return struct.unpack("I", struct.pack("f", x))[0]

# In tiny_bs8, impulse at in[0] = 1e-42 -> in biquad, pos=64 has lane 3 (idx=67 -> out[352+67]=out[419]) == 0x00000000!
# Let's probe modifying in[68..71] (which are x[b+4..b+7] of block pos=64) to -1.0, +1.0, -0.0!
tests = [
    ("baseline (all +0.0)", {}),
    ("x[64..67] = -0.0", {64: -0.0, 65: -0.0, 66: -0.0, 67: -0.0}),
    ("x[68..71] = -1.0", {68: -1.0, 69: -1.0, 70: -1.0, 71: -1.0}),
    ("x[68] = -1.0", {68: -1.0}),
    ("x[69] = -1.0", {69: -1.0}),
    ("x[70] = -1.0", {70: -1.0}),
    ("x[71] = -1.0", {71: -1.0}),
    ("x[64..71] = -0.0", {i: -0.0 for i in range(64, 72)}),
    ("x[68..71] = -0.0", {i: -0.0 for i in range(68, 72)}),
]

for name, mods in tests:
    buf = array.array("f", [0.0] * (512 * 2))
    buf[0] = 1e-42
    for idx, val in mods.items():
        buf[idx * 2] = val
    out = oracle.run_box("LSM", buf, in_ch=2, mvsc=0.75, block_size=8, protection="off", pilot="off")
    ch0 = out[0::4]
    # Check out[352+64 .. 352+67] = out[416..419]
    vals = [f"{fbits(ch0[416+k]):08x}" for k in range(4)]
    print(f"{name:22s} -> out[416..419] = {vals}")
