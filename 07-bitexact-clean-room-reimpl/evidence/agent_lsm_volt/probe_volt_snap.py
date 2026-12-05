import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

ones = array.array("f", [1.0] * (2048 * 2))
for pg in [-0.1, -1.0, -6.0, -20.0, -40.0, +6.0]:
    g_end = libm.expf(f32(pg * math.log(10.0) / 20.0))
    u_end = struct.unpack("I", struct.pack("f", g_end))[0]
    for bs in [1, 512]:
        ref = oracle.run_box("AUVolumeTaper", ones, in_ch=2, mvsc=1.0, block_size=bs,
                             overrides=[("AUVolumeTaper", 5, pg)])[0::2]
        snap = next((i for i, v in enumerate(ref) if struct.unpack("I", struct.pack("f", v))[0] == u_end), -1)
        prev = ref[snap - 1] if snap > 0 else 0.0
        abs_d = abs(prev - g_end)
        rel_d = abs_d / g_end
        db_d = abs(20.0 * math.log10(prev / g_end)) if prev > 0 else 0.0
        print(f"pg={pg:+5.1f} bs={bs:3d}: snap={snap:4d} (blk={snap//bs if snap>=0 else -1:4d}) | prev-g={abs_d:.6e} rel={rel_d:.6e} db={db_d:.6f}")
