import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

box_hf = "ControlFreakHF"
N = 1024
imp = array.array("f", [0.0] * (N * 2))
imp[100 * 2] = 1.0

print("================ 1. DeEsser flav=0 bs sweep (1..16, 512) ================")
refs = {}
for bs in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 512]:
    refs[bs] = oracle.run_box(box_hf, imp, 2, block_size=bs,
                              overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 12.0), (box_hf, 10, 0)])
for bs in [2, 3, 4, 5, 7, 8, 9, 15, 16, 512]:
    d1 = sum(1 for a, b in zip(refs[1], refs[bs]) if a != b)
    d4 = sum(1 for a, b in zip(refs[4], refs[bs]) if a != b)
    d8 = sum(1 for a, b in zip(refs[8], refs[bs]) if a != b)
    print(f"  bs={bs:3d}: vs bs1={d1:4d} | vs bs4={d4:4d} | vs bs8={d8:4d}")

print("\n================ 2. 2x OS flav=0 impulse response exact support & symmetry ================")
os0 = oracle.run_box(box_hf, imp, 2, block_size=512,
                     overrides=[(box_hf, 14, 0), (box_hf, 1, 1), (box_hf, 19, 0.0), (box_hf, 10, 0)])
nz = [(i, os0[2*i]) for i in range(N) if os0[2*i] != 0.0]
print(f"  Nonzero frames: {len(nz)}, range={nz[0][0]}..{nz[-1][0]} (center=124 -> [{nz[0][0]-124}..{nz[-1][0]-124}])")
for k in range(25):
    v_lo = os0[2*(124 - k)]
    v_hi = os0[2*(124 + k)]
    print(f"    k={k:2d}: y[124-k]={v_lo:+.10f} ({hex(f2u(v_lo))})  y[124+k]={v_hi:+.10f} ({hex(f2u(v_hi))})  du={f2u(v_hi)-f2u(v_lo):+d}")

# Also check if 2x OS flav=0 is 100% scale-invariant (A=0.5, 1.0, 2.0) and check exact impulse at frame 100 vs 101!
imp2 = array.array("f", [0.0] * (N * 2))
imp2[100 * 2] = 0.5
os0_half = oracle.run_box(box_hf, imp2, 2, block_size=512,
                          overrides=[(box_hf, 14, 0), (box_hf, 1, 1), (box_hf, 19, 0.0), (box_hf, 10, 0)])
nd_scale = sum(1 for i in range(N) if os0_half[2*i] * 2.0 != os0[2*i])
print(f"  2x OS flav=0 scale by 0.5 vs 1.0 exact diffs: {nd_scale}")

print("\n================ 3. HF detector biquad bs sweep (on 10 kHz 2-tone) ================")
# Note: det_D updates per block with r_blk = exp(-n/(0.1*sr)), so changing bs changes det_D slightly.
# Instead, run ONE block of 512 vs 2 blocks? No, run block 0 ONLY (where det_D starts at 0) with bs=8 vs bs=512?
# Even simpler: check on system_sounds_v100_Poff whether LsmBiquad (3-tier) vs vDSP_biquad vs ScalarBiquad matches blk 188..215!
print("  (Ready to test LsmBiquad for both DeEsser and HF detector in C!)")
