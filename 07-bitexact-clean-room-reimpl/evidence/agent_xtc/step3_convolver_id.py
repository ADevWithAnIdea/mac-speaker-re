"""Step 3: Identify exact steady-state convolver architecture and crossfade settling frame."""
import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_impulse(n_frames, pos, ch=0, amp=1.0):
    buf = array.array("f", [0.0]) * (n_frames * 2)
    buf[pos * 2 + ch] = amp
    return buf

# 1. Check where steady state settles completely (0 ULP vs pos=20480)
N = 22528
ref_o = oracle.run_box("XTC", make_impulse(N, 20480, ch=0), in_ch=2, block_size=512)
ref_L, ref_R = oracle.deinterleave(ref_o, 2)
hL_ref = ref_L[20480:20480+512]
hR_ref = ref_R[20480:20480+512]

print("=== Settling check (bs=512, vs pos=20480) ===")
for blk in range(9, 22):
    pos = blk * 512
    o = oracle.run_box("XTC", make_impulse(N, pos, ch=0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    cL = oracle.compare_f32(hL_ref, L[pos:pos+512])
    cR = oracle.compare_f32(hR_ref, R[pos:pos+512])
    print(f"  blk={blk:2d} pos={pos:5d}: LL diffs={cL['diffs']:3d} max_ulp={cL['max_ulp']:8d} max_abs={cL['max_abs']:.3e} | RL diffs={cR['diffs']:3d} max_ulp={cR['max_ulp']:8d}")

# 2. Check system_sounds frames 5632..16383 and 10240..16383 for bs=256 vs 512
sys_in_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
x_full = oracle.read_f32(sys_in_path)[:16384 * 2]
y512 = oracle.run_box("XTC", x_full, in_ch=2, block_size=512)
y256 = oracle.run_box("XTC", x_full, in_ch=2, block_size=256)
print("\n=== system_sounds bs=256 vs 512 by slice ===")
for start in [0, 4608, 4800, 5120, 5216, 5632, 6144, 8192, 10240]:
    c = oracle.compare_f32(y512[start*2:], y256[start*2:])
    print(f"  [{start:5d}..16383]:", oracle.fmt_cmp("", c))

# 3. Inspect impulse support and non-zero pattern for bs=1, 64, 128, 256, 512, 1024 at pos=10240 and 10240+1
print("\n=== Non-zero lag structure for different bs (impulse at 10240 and 10241) ===")
for bs in [1, 64, 128, 256, 512, 1024]:
    for sh in [0, 1, 63, 127, 255]:
        if sh >= bs and bs > 1 and sh not in (1, 127, 255):
            continue
        pos = 10240 + sh
        o = oracle.run_box("XTC", make_impulse(12288, pos, ch=0), in_ch=2, block_size=bs)
        L, R = oracle.deinterleave(o, 2)
        nz = [i for i in range(12288) if L[i] != 0.0]
        print(f"  bs={bs:4d} pos={pos:5d} (sh={sh:3d}): abs_nz=[{min(nz)}, {max(nz)}] rel_nz=[{min(nz)-pos:+4d}, {max(nz)-pos:+4d}] cnt={len(nz)}")
