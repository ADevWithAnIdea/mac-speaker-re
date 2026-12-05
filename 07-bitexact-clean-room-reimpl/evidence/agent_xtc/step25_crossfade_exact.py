"""Step 25: Inspect the exact anomaly at pos=5110 (crossing 5120) AND exact crossfade ramp g(t) for t=0..4810!"""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_imp(n, pos, ch=0):
    b = array.array("f", [0.0]) * (n * 2)
    b[pos * 2 + ch] = 1.0
    return b

N = 12288
o_ss = oracle.run_box("XTC", make_imp(N, 10240, 0), in_ch=2, block_size=512)
hL_new, hR_new = oracle.deinterleave(o_ss, 2)
hL_new = list(hL_new[10240:10240+95])
hR_new = list(hR_new[10240:10240+95])

# 1. Inspect pos=5110 vs steady state across lags k=0..94!
o5110 = oracle.run_box("XTC", make_imp(N, 5110, 0), in_ch=2, block_size=512)
L5110, R5110 = oracle.deinterleave(o5110, 2)
print("=== pos=5110 (block 9->10 boundary at k=10, i.e., t=5120) vs h_new ===")
for k in [0, 8, 9, 10, 11, 12, 13, 14, 15, 20, 30, 46, 47, 48, 50, 90, 94]:
    print(f"  k={k:2d} (t={5110+k:4d}): L={L5110[5110+k]:+.8f} h_new={hL_new[k]:+.8f} diff={L5110[5110+k]-hL_new[k]:+.3e} | R_diff={R5110[5110+k]-hR_new[k]:+.3e}")

# Also check pos=5110 with bs=256!
o5110_256 = oracle.run_box("XTC", make_imp(N, 5110, 0), in_ch=2, block_size=256)
L5110_256, _ = oracle.deinterleave(o5110_256, 2)
print("  bs=256 at pos=5110, k=47:", L5110_256[5110+47], "diff vs h_new:", L5110_256[5110+47] - hL_new[47])

# Check pos=4854 (crossing 4864 for bs=256!)
o4854_256 = oracle.run_box("XTC", make_imp(N, 4854, 0), in_ch=2, block_size=256)
L4854_256, _ = oracle.deinterleave(o4854_256, 2)
print("  bs=256 at pos=4854 (boundary 4864 at k=10), k=47:", L4854_256[4854+47], "diff vs h_new:", L4854_256[4854+47] - hL_new[47])

# 2. Check exact crossfade g(t) by feeding a 2000 Hz Side sine (L=+sin, R=-sin) and solving:
#    y(t) = (1 - g(t)) * y_old(t) + g(t) * y_new(t)
#    => g(t) = (y(t) - y_old(t)) / (y_new(t) - y_old(t))
# Even cleaner! Feed a constant pulse or Side random noise (fixed seed) so y_new(t) - y_old(t) is large everywhere!
import random
rng = random.Random(42)
M = 6144
x_noise = array.array("f", [0.0]) * (M * 2)
for i in range(M):
    v = rng.uniform(-1.0, 1.0)
    x_noise[i * 2] = v
    x_noise[i * 2 + 1] = -v

y_cf = oracle.run_box("XTC", x_noise, in_ch=2, block_size=512)
y_cf_L, _ = oracle.deinterleave(y_cf, 2)

# Get steady-state y_old (by prepending 10240 zeros with defparams!) and y_new (by prepending 10240 zeros with default!)
x_pad = array.array("f", [0.0]) * (10240 * 2) + x_noise
y_new_pad = oracle.run_box("XTC", x_pad, in_ch=2, block_size=512)
y_new_L, _ = oracle.deinterleave(y_new_pad, 2)
y_new_L = y_new_L[10240:]

y_old_pad = oracle.run_box("XTC", x_pad, in_ch=2, block_size=512, overrides=[
    ("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
    ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0),
])
y_old_L, _ = oracle.deinterleave(y_old_pad, 2)
y_old_L = y_old_L[10240:]

print("\n=== Solved crossfade gain g(t) = (y_cf - y_old) / (y_new - y_old) on Side noise (bs=512) ===")
for t in [0, 1, 2, 3, 4, 5, 10, 50, 100, 255, 256, 511, 512, 513, 1023, 1024, 2399, 2400, 2401,
          4607, 4608, 4795, 4796, 4797, 4798, 4799, 4800, 4801, 4802, 5118, 5119, 5120, 5121, 5130, 5150, 5215, 5216]:
    denom = y_new_L[t] - y_old_L[t]
    if abs(denom) > 0.05:
        g = (y_cf_L[t] - y_old_L[t]) / denom
        lin = min(1.0, t / 4800.0)
        print(f"  t={t:4d}: g={g:+.9f}  t/4800={lin:+.9f}  err={g-lin:+.3e}  (y_cf-y_new={y_cf_L[t]-y_new_L[t]:+.3e})")
    else:
        print(f"  t={t:4d}: denom too small ({denom:+.3e}), y_cf-y_new={y_cf_L[t]-y_new_L[t]:+.3e}")

# Check exact error of (1 - g(t)) * y_old + g(t) * y_new across [0..4800], [4801..5119], [5120..5215], [5216..6143]!
for name, a, b in [("0..4799", 0, 4800), ("4800..5119", 4800, 5120), ("5120..5215", 5120, 5216), ("5216..6143", 5216, 6144)]:
    errs = []
    for t in range(a, b):
        g = min(1.0, t / 4800.0)
        pred = (1.0 - g) * y_old_L[t] + g * y_new_L[t]
        errs.append(abs(y_cf_L[t] - pred))
    print(f"  Slice [{name:10s}]: max_err={max(errs):.3e}, rms_err={math.sqrt(sum(e*e for e in errs)/len(errs)):.3e}")
