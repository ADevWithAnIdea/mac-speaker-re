import array
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def fbits(x):
    return struct.unpack("I", struct.pack("f", x))[0]

# Test 1: Pure -0.0 input across bs=1, 4, 8
neg0 = array.array("f", [-0.0] * (512 * 2))
for bs in [1, 4, 8]:
    out = oracle.run_box("LSM", neg0, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    # Check frame 400 (after 352 delay) across all 4 channels
    vals = [f"{fbits(out[400*4 + c]):08x}" for c in range(4)]
    print(f"pure -0.0 bs={bs}: frame 400 ch[0..3] = {vals}")

# Test 2: Tiny negative impulse to see if bs=1 or bs=4 EVER outputs -0.0!
imp = array.array("f", [0.0] * (1024 * 2))
imp[0] = -1e-42
for bs in [1, 4, 8]:
    out = oracle.run_box("LSM", imp, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    ch0 = out[0::4]
    negz = [i for i, v in enumerate(ch0) if fbits(v) == 0x80000000]
    posz_after_352 = [i for i, v in enumerate(ch0[352:], 352) if fbits(v) == 0x00000000]
    print(f"imp -1e-42 bs={bs}: count(-0.0)={len(negz)}, count(+0.0 after 352)={len(posz_after_352)}, first +0.0={posz_after_352[:5]}")

# Test 3: Check if LSM can EVER output -0.0 on ch0 with bs=1, 4, 8!
# Feed x[0] = -1.0, x[1] = 0 -> wait, feed tiny x[0] = -1e-45 (min subnormal) and -0.0!
imp2 = array.array("f", [-0.0] * (512 * 2))
imp2[0] = struct.unpack("f", struct.pack("I", 0x80000001))[0]  # -1 * 2^-149
for bs in [1, 4, 8]:
    out = oracle.run_box("LSM", imp2, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    ch0 = out[0::4]
    print(f"-minsubnorm bs={bs}: out[352..360] = {[f'{fbits(ch0[352+k]):08x}' for k in range(8)]}")
