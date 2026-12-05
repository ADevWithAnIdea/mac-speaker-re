"""Probe 02: Block-size micro-probing (bs = 1..16) of AUVolumeTaper's gain smoother.

Hypothesis:
  1) Running PreGain=-6.0 at bs=1 collapses the linear input ramp to 1 sample, exposing
     the pure step response of the 1-pole smoother so we can read exact (b0, r) to 0 ULP.
  2) Running mvsc=1.0 and 0.5 at bs=1..16 exposes the exact SIMD vector width and tail path.
"""

import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle

ones = array.array("f", [1.0] * (64 * 2))

print("=== 1) mvsc=1.0 and 0.5 at bs=1,2,4,7,8,9,15,16 ===")
for v in [1.0, 0.5]:
    print(f"\n--- mvsc={v} ---")
    for bs in [1, 2, 4, 7, 8, 9, 15, 16]:
        L = oracle.run_box("AUVolumeTaper", ones, in_ch=2, mvsc=v, block_size=bs)[0::2]
        g_ss = L[bs]
        u_ss = struct.unpack("I", struct.pack("f", g_ss))[0]
        ulps = [struct.unpack("I", struct.pack("f", L[i]))[0] - u_ss for i in range(bs)]
        print(f"  bs={bs:2d}: {ulps}")

print("\n=== 2) PreGain=-6.0 at bs=1 (pure step response!) ===")
ones2 = array.array("f", [1.0] * (128 * 2))
L1 = oracle.run_box("AUVolumeTaper", ones2, in_ch=2, mvsc=1.0, block_size=1,
                    overrides=[("AUVolumeTaper", 5, -6.0)])[0::2]
for i in range(16):
    print(f"  n={i:2d}: L={L1[i]:.10f} ({hex(struct.unpack('I', struct.pack('f', L1[i]))[0])})")

print("\n=== 3) PreGain=-6.0 at bs=2, 4, 8 ===")
for bs in [2, 4, 8]:
    Lb = oracle.run_box("AUVolumeTaper", ones2, in_ch=2, mvsc=1.0, block_size=bs,
                        overrides=[("AUVolumeTaper", 5, -6.0)])[0::2]
    print(f"  bs={bs}: L[0..9] = {[round(x, 8) for x in Lb[:10]]}")
