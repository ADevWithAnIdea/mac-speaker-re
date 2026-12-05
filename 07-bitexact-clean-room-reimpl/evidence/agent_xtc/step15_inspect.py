"""Step 15: Inspect refs[256][266] vs preds[256][266], check MuteEffect==0.5*Mix0, and check ALL DFT alignment/layout combos!"""
import array
import ctypes
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")
lib = ctypes.CDLL(str(SCRATCH / "libstep14.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.get_var1.argtypes = [_fp, ctypes.c_int, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
# 1. Check MuteEffect vs 0.5 * Mix0
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
o_mix0 = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
o_me   = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=[("XTC", 8, 1.0)])
L0, _ = oracle.deinterleave(o_mix0, 2)
Lme, _ = oracle.deinterleave(o_me, 2)
half_L0 = array.array("f", [v * 0.5 for v in L0[10240:10240+512]])
print("0.5 * Mix0 vs MuteEffect:", oracle.fmt_cmp("", oracle.compare_f32(half_L0, Lme[10240:10240+512])))

# 2. Check refs[256][266] vs preds[256][266]
imp256 = array.array("f", [0.0]) * (N * 2); imp256[(10240 + 256) * 2] = 1.0
o256 = oracle.run_box("XTC", imp256, in_ch=2, block_size=512, overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
L256, _ = oracle.deinterleave(o256, 2)
r256 = L256[10240:10240+512]
p256 = array.array("f", [0.0]) * 512
lib.get_var1(ptr(p256), 256, 10)
print(f"\nsh=256 peak [266]: ref={r256[266]:.9f} ({hex(struct.unpack('<I', struct.pack('<f', r256[266]))[0])})  pred={p256[266]:.9f} ({hex(struct.unpack('<I', struct.pack('<f', p256[266]))[0])})")
for k in range(260, 272):
    print(f"  k={k}: ref={r256[k]:+.9e}  pred={p256[k]:+.9e}  diff={r256[k]-p256[k]:+.3e}")

# 3. Check spectrum (exact f64 DFT of length 640? No, check length-512 spectrum of r0-delta[10] vs p0-delta[10])
# Even better: check if r0 and p0 have same exact values on ANY subset (even/odd, mod 5, mod 4, mod 8, etc.)!
r0 = L0[10240:10240+512]
p0 = array.array("f", [0.0]) * 512
lib.get_var1(ptr(p0), 0, 10)
print("\nCompare r0 vs p0 first 16 lags:")
for k in range(16):
    print(f"  k={k:2d}: ref={r0[k]:+.9e}  pred={p0[k]:+.9e}  diff={r0[k]-p0[k]:+.3e}")

# Check correlation by residue mod 2, mod 4, mod 5, mod 8!
for mod in [2, 4, 5]:
    vals = []
    for rem in range(mod):
        xs = [r256[i] for i in range(rem, 512, mod) if i != 266]
        ys = [p256[i] for i in range(rem, 512, mod) if i != 266]
        dot = sum(a*b for a,b in zip(xs, ys))
        nx = math.sqrt(sum(a*a for a in xs))
        ny = math.sqrt(sum(a*a for a in ys))
        vals.append(f"{rem}:{dot/(nx*ny):+.3f}")
    print(f"sh=256 corr by i%{mod}: " + " ".join(vals))
