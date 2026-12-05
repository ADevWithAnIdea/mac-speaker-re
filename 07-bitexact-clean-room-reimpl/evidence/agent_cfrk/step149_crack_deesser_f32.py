import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

box_hf = "ControlFreakHF"

# 1. Inspect EXACT diffs of bs=1 vs bs=2 on DeEsser flav=0 (imp[100]=1.0)
N = 1024
imp = array.array("f", [0.0] * (N * 2))
imp[100 * 2] = 1.0
o1 = oracle.run_box(box_hf, imp, 2, block_size=1, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, 10, 0)])
o2 = oracle.run_box(box_hf, imp, 2, block_size=2, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, 10, 0)])
print("=== 1. DeEsser flav=0: exact impulse response y[100..120] for bs=1 vs bs=2 ===")
for i in range(100, 120):
    print(f"  i={i:3d}: bs1={o1[2*i]:+.10e} ({hex(f2u(o1[2*i]))})  bs2={o2[2*i]:+.10e} ({hex(f2u(o2[2*i]))})  {'DIFF' if o1[2*i]!=o2[2*i] else ''}")

# Wait: test DeEsser flav=0 with impulse at frame 100 vs frame 101 at bs=2!
imp101 = array.array("f", [0.0] * (N * 2))
imp101[101 * 2] = 1.0
o2_101 = oracle.run_box(box_hf, imp101, 2, block_size=2, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, 10, 0)])
nd_shift = sum(1 for k in range(50) if o2[2*(100+k)] != o2_101[2*(101+k)])
print(f"  Shift invariance at bs=2 (imp@100 vs imp@101): diffs={nd_shift}")

# 2. Extract exact Pre-DeEsser and Post-DeEsser transfer functions via flav=1 on tiny vs moderate impulse!
# Wait: at flav=0, y = Post(Pre(x))!
# Notice: if x is scaled by 0.5, does flav=0 scale by EXACTLY 0.5?!
imp_h = array.array("f", [0.0] * (N * 2))
imp_h[100 * 2] = 0.5
o2_h = oracle.run_box(box_hf, imp_h, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, 10, 0)])
nd_sc = sum(1 for i in range(100, 130) if o2_h[2*i] * 2.0 != o2[2*i])
print(f"  Scale invariance (0.5 vs 1.0) of DeEsser flav=0: diffs={nd_sc}")
for i in range(100, 106):
    print(f"    i={i}: 1.0->{o2[2*i]:+.10e}, 2*0.5->{2*o2_h[2*i]:+.10e}")

# 3. Also test DeEsser flav=0 with de=6 dB, 12 dB, 18 dB!
for de in [6.0, 12.0, 18.0]:
    od = oracle.run_box(box_hf, imp, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, de), (box_hf, 10, 0)])
    print(f"  DeEsser flav=0 de={de:4.1f} dB: y[100..104] = {[f'{od[2*i]:+.4e}' for i in range(100, 105)]}")

# 4. Also inspect 2x OS flav=0 vs our current OS1_HALF!
print("\n=== 2. Compare 2x OS flav=0 oracle vs our Stage09ControlFreak (os=1, de=0) ===")
# Wait: Stage09ControlFreak doesn't expose flav=0 yet, so compute 2x up -> 2x down directly in Python with OS1_HALF!
OS1_HALF = [
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
]
os0 = oracle.run_box(box_hf, imp, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 1), (box_hf, 19, 0.0), (box_hf, 10, 0)])
h49 = [OS1_HALF[abs(i - 24)] for i in range(49)]
# Impulse at 100 -> 2x up gives u_up[n] = 2 * h49[n] for n=0..48
# 2x down decimated by 2 gives y[124 + k] = sum_{m=0..48} h49[m] * u_up[2*(24+k) - m]
max_ac_err = 0.0
for k in range(-24, 25):
    s = 0.0
    for m in range(49):
        j = 2*(24 + k) - m
        if 0 <= j < 49:
            s += h49[m] * (2.0 * h49[j])
    err = s - os0[2*(124 + k)]
    if abs(err) > max_ac_err: max_ac_err = abs(err)
    if abs(k) <= 8:
        print(f"  k={k:+3d}: oracle={os0[2*(124+k)]:+.10f}  model={s:+.10f}  err={err:+.3e}")
print(f"  max |ac_model - ac_oracle| = {max_ac_err:.3e}")
