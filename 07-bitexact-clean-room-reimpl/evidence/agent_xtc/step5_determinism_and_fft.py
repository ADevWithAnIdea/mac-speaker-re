"""Step 5: Check determinism, exact jump point for sh in bs=512, and inspect blk=0..10 in detail."""
import array
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_impulse(n_frames, pos, ch=0, amp=1.0):
    buf = array.array("f", [0.0]) * (n_frames * 2)
    buf[pos * 2 + ch] = amp
    return buf

# 1. Determinism test: run exact same call 3 times for pos=5120 and pos=10240
print("=== Determinism test ===")
for pos in [0, 5120, 6144, 10240]:
    a = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=512)
    b = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=512)
    c = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=512)
    print(f"  pos={pos:5d}: a==b: {oracle.compare_f32(a,b)['exact']} (diffs={oracle.compare_f32(a,b)['diffs']}), a==c: {oracle.compare_f32(a,c)['exact']} (diffs={oracle.compare_f32(a,c)['diffs']})")

# 2. Check exact jump point of sh for bs=512 (between 255 and 414)
print("\n=== bs=512 jump point for abs_nz max (base=10240) ===")
for sh in [255, 256, 300, 350, 383, 384, 385, 400, 410, 414, 415, 416]:
    pos = 10240 + sh
    o = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    nz = [i for i in range(12288) if L[i] != 0.0]
    print(f"  sh={sh:3d} (512-sh={512-sh:3d}): abs_nz=[{min(nz)}, {max(nz)}] span={max(nz)-min(nz)+1}")

# 3. Check BypassMode = 0, 1, 2 on impulse at pos=0 and pos=10240
print("\n=== BypassMode = 0, 1, 2 at pos=0 and pos=10240 ===")
for bm in [0, 1, 2]:
    for pos in [0, 10240]:
        o = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=512, overrides=[("XTC", 0, float(bm))])
        L, R = oracle.deinterleave(o, 2)
        nz_big = [(i - pos, L[i], R[i]) for i in range(pos, min(pos+128, 12288)) if abs(L[i]) > 1e-4 or abs(R[i]) > 1e-4]
        print(f"  BypassMode={bm} pos={pos:5d}: big taps count={len(nz_big)}, first3={[(k, round(l,6), round(r,6)) for k,l,r in nz_big[:3]]}, at k=10: L={L[pos+10]:.6f} R={R[pos+10]:.6f}")

# 4. Check blk=10..20 again: WHY did blk=10..19 differ from blk=20 if deterministic?
# Let's inspect blk=10 vs blk=20 diffs in detail!
o10 = oracle.run_box("XTC", make_impulse(12288, 5120, ch=0), in_ch=2, block_size=512)
o20 = oracle.run_box("XTC", make_impulse(12288, 10240, ch=0), in_ch=2, block_size=512)
L10, R10 = oracle.deinterleave(o10, 2)
L20, R20 = oracle.deinterleave(o20, 2)
print("\n=== blk=10 (5120) vs blk=20 (10240) first 15 lags ===")
for k in range(15):
    print(f"  k={k:2d}: L10={L10[5120+k]:+.9e}  L20={L20[10240+k]:+.9e}  diff={L10[5120+k]-L20[10240+k]:+.3e}")
