"""Step 10: Inspect Mix=0% (h = delta[10]) in full detail across bs and FIR lengths!"""
import array
import cmath
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_impulse(n_frames, pos, ch=0, amp=1.0):
    buf = array.array("f", [0.0]) * (n_frames * 2)
    buf[pos * 2 + ch] = amp
    return buf

N = 12288
out_mix0 = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512,
                          overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
L0, R0 = oracle.deinterleave(out_mix0, 2)
ref = L0[10240:10240+512]

print("=== Mix=0% (bs=512, pos=10240) stats ===")
errs = [ref[i] - (1.0 if i == 10 else 0.0) for i in range(512)]
print(f"  max_abs_err = {max(abs(e) for e in errs):.3e}")
print(f"  rms_err     = {math.sqrt(sum(e*e for e in errs)/512):.3e}")
print(f"  lags 0..19: {[f'{ref[i]:+.3e}' for i in range(20)]}")
print(f"  lags 90..105: {[f'{ref[i]:+.3e}' for i in range(90, 106)]}")
print(f"  lags 500..511: {[f'{ref[i]:+.3e}' for i in range(500, 512)]}")

# Check if ref[10+k] vs ref[10-k] has symmetry or periodicity!
print("\n=== Check periodicity of error signal in Mix=0% ===")
for period in [64, 128, 160, 256, 320, 512]:
    diffs = [abs(errs[i] - errs[i + period]) for i in range(512 - period) if i != 10 and i + period != 10]
    if diffs:
        print(f"  period={period:3d}: max_diff={max(diffs):.3e}, rms_diff={math.sqrt(sum(d*d for d in diffs)/len(diffs)):.3e}")

# Check Mix=0% with impulse at pos=10240 + sh for sh=0, 1, 2, 10, 128, 383, 384!
print("\n=== Mix=0% shift invariance (bs=512) ===")
for sh in [0, 1, 2, 10, 128, 383, 384]:
    o = oracle.run_box("XTC", make_impulse(N, 10240 + sh, ch=0), in_ch=2, block_size=512,
                       overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
    L, _ = oracle.deinterleave(o, 2)
    b = L[10240:10240+512]
    b_next = L[10752:10752+512]
    print(f"  sh={sh:3d}: blk0[0]={b[0]:+.3e} blk0[sh+10]={b[sh+10] if sh+10<512 else 0:.8f} | blk1 max={max(abs(v) for v in b_next):.3e} blk1[0]={b_next[0]:+.3e}")

# Check Mix=0% with FIR=1ms (48), 2ms (96), 3ms (144), 4ms (192), 6ms (288), 8ms (384)
print("\n=== Mix=0% across FIR lengths (bs=512, pos=10240) ===")
for ms in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
    o = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512,
                       overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 12, ms)])
    L, _ = oracle.deinterleave(o, 2)
    b = L[10240:10240+512]
    pk = max(range(512), key=lambda i: abs(b[i]))
    print(f"  FIR={ms:4.1f}ms ({int(round(ms*48)):3d}t): pk={pk:2d} val={b[pk]:.9f} b[0]={b[0]:+.9e} b[1]={b[1]:+.9e}")

# Check Mix=0% with bs=64, 128, 256, 512 (impulse at 10240)
print("\n=== Mix=0% across block sizes (pos=10240) ===")
for bs in [1, 64, 128, 256, 512]:
    o = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=bs,
                       overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0)])
    L, _ = oracle.deinterleave(o, 2)
    b = L[10240:10240+20]
    print(f"  bs={bs:3d}: b[0]={b[0]:+.9e} b[1]={b[1]:+.9e} b[10]={b[10]:.9f}")
