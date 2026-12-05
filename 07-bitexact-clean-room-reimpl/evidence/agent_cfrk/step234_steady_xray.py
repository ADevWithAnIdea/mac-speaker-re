"""Clean-room steady-state X-ray of BOTH d_blk AND D -> sf using exact vDSP_vpoly + vDSP_biquadm."""
import array
import ctypes
import math
import struct
import subprocess
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
box = "ControlFreakHF"
ov = [(box, 14, 0), (box, 16, 1), (box, 1, 0), (box, 19, 0), (box, 18, 20.0)]

sr = 48000.0
f_hi = 106.0 * sr / 512.0  # 9937.5 Hz
f_lo = 1.0 * sr / 512.0    # 93.75 Hz

# 40 steady-state steps across D in [-40, -30], 200 blocks each (r^200 = 6.7e-10 -> exact fixed point!)
n_steps = 40
blk_per_step = 200
total_frames = n_steps * blk_per_step * 512
buf = array.array("f", [0.0]) * (total_frames * 2)
ratios_db = [-40.8 + 10.2 * k / (n_steps - 1) for k in range(n_steps)]

for k, rdb in enumerate(ratios_db):
    a_lo = 0.5
    a_hi = a_lo * (10.0 ** ((rdb + 1.5) / 20.0))
    base = k * blk_per_step * 512
    for i in range(blk_per_step * 512):
        v = a_lo * math.sin(2.0 * math.pi * f_lo * i / sr) + a_hi * math.sin(2.0 * math.pi * f_hi * i / sr)
        buf[(base + i) * 2] = v
        buf[(base + i) * 2 + 1] = v

out = oracle.run_box(box, buf, 2, block_size=512, overrides=ov)

# Save ONLY last 4 blocks of each step (for biquad settle + exact last-block comparison)
# Actually save the whole input/output for last 20 blocks of each step, or just save all of step 0..39 last block + 10 warmup blocks
with open(f"{SCRATCH}/steady40_in.f32", "wb") as f:
    for k in range(n_steps):
        # save last 16 blocks of step k (channel 0 only, stereo identical)
        s = ((k + 1) * blk_per_step - 16) * 512
        e = (k + 1) * blk_per_step * 512
        arr = array.array("f", [buf[i * 2] for i in range(s, e)])
        arr.tofile(f)
with open(f"{SCRATCH}/steady40_out.f32", "wb") as f:
    for k in range(n_steps):
        s = ((k + 1) * blk_per_step - 1) * 512
        e = (k + 1) * blk_per_step * 512
        arr = array.array("f", [out[i * 2] for i in range(s, e)])
        arr.tofile(f)
print("Saved steady40_in.f32 and steady40_out.f32")
