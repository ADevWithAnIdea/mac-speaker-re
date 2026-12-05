"""Probe 01: Black-box characterization of AUVolumeTaper (06_AUVolumeTaper) Block 0 gain trajectory.

Hypothesis:
  Sending x[n] = 1.0 (constant DC) through isolated AUVolumeTaper directly reveals the
  exact IEEE-754 float32 multiplier g[n] applied at every sample n in Block 0 and Block 1+.
  We also sweep mvsc, block_size, and inspect AUVolumeTaper's public parameters (Ramp, PreGain, etc.).
"""

import array
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle
from mac_primitives import f32, libm

# Print all AUVolumeTaper public parameters
params = oracle.get_box_params("AID37_general", "AUVolumeTaper")
print("=== AUVolumeTaper parameters ===")
for pid in sorted(params):
    p = params[pid]
    print(f"  [{pid:3d}] {p['name']:28s} = {p.get('val', p.get('cur'))}")

# Send constant 1.0 stereo for 1024 frames (2 blocks of 512)
ones = array.array("f", [1.0] * (1024 * 2))

for v in [1.0, 0.5, 0.37, 0.25]:
    for bs in [512, 256]:
        out = oracle.run_box("AUVolumeTaper", ones, in_ch=2, mvsc=v, block_size=bs)
        L = out[0::2]
        g_ss = L[bs]
        u_ss = struct.unpack("I", struct.pack("f", g_ss))[0]
        # Print first 10 samples of block 0, middle, last 5 of block 0, first 3 of block 1
        print(f"\n--- mvsc={v}, block_size={bs}, g_ss={g_ss:.10g} ({hex(u_ss)}) ---")
        diff_idxs = [i for i in range(len(L)) if struct.unpack("I", struct.pack("f", L[i]))[0] != u_ss]
        print(f"  samples != g_ss: {len(diff_idxs)} (min={min(diff_idxs) if diff_idxs else None}, max={max(diff_idxs) if diff_idxs else None})")
        for i in [0, 1, 2, 3, 4, 5, 16, 64, 128, bs - 4, bs - 3, bs - 2, bs - 1, bs]:
            if i < len(L):
                ui = struct.unpack("I", struct.pack("f", L[i]))[0]
                ulp = int(ui) - int(u_ss)
                print(f"    n={i:4d}: g={L[i]:.10g}  bits={hex(ui)}  ulp_vs_ss={ulp:+d}")
