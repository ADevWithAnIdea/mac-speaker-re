"""Step 4: Nail down exact FFT convolver geometry and crossfade settling."""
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

# 1. Check impulse at sh = bs-1 and sh = 511 for bs = 1, 64, 128, 256, 512, 1024
print("=== Impulse non-zero range at block boundaries (base=10240) ===")
for bs in [1, 32, 64, 128, 256, 384, 512, 1024]:
    for sh in [0, bs - 1]:
        pos = 10240 + sh
        o = oracle.run_box("XTC", make_impulse(14336, pos, ch=0), in_ch=2, block_size=bs)
        L, R = oracle.deinterleave(o, 2)
        nz = [i for i in range(14336) if L[i] != 0.0]
        print(f"  bs={bs:4d} sh={sh:4d} pos={pos:5d}: abs_nz=[{min(nz):5d}, {max(nz):5d}] span={max(nz)-min(nz)+1:4d} rel=[{min(nz)-pos:+5d}, {max(nz)-pos:+5d}]")

# 2. Check bs=512 with sh = 400, 416, 417, 418, 500, 511 (around 512 - 96 = 416!)
print("\n=== bs=512 around sh = 512 - 96 = 416 ===")
for sh in [414, 415, 416, 417, 418, 511]:
    pos = 10240 + sh
    o = oracle.run_box("XTC", make_impulse(14336, pos, ch=0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    nz = [i for i in range(14336) if L[i] != 0.0]
    print(f"  bs=512 sh={sh:3d} pos={pos:5d}: abs_nz=[{min(nz):5d}, {max(nz):5d}] span={max(nz)-min(nz)+1:4d}")

# 3. Check what changes between blk=10..20! Print LL[pos + 10] (peak tap ~0.968) and LL[pos + 0]
print("\n=== Peak tap h_LL[10] and h_RL[10] across blk=0..21 (bs=512) ===")
N = 12288
for blk in range(22):
    pos = blk * 512
    o = oracle.run_box("XTC", make_impulse(N, pos, ch=0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    print(f"  blk={blk:2d} pos={pos:5d}: hLL[10]={L[pos+10]:.9f} hRL[10]={R[pos+10]:.9f} sum={L[pos+10]+R[pos+10]:.9f} hLL[0]={L[pos]:+.9e}")

# 4. Also check FIR Filter Length parameter (id=12, default 2 ms = 96 samples)!
# Test FIR length = 4 ms (192 samples), 8 ms (384 samples), 10 ms (480 samples), 12 ms (576 samples)!
print("\n=== Varying FIR Filter Length (param 12, ms) with bs=512, pos=10240 ===")
for ms in [1.0, 2.0, 4.0, 8.0, 12.0]:
    o = oracle.run_box("XTC", make_impulse(14336, 10240, ch=0), in_ch=2, block_size=512, overrides=[("XTC", 12, ms)])
    L, R = oracle.deinterleave(o, 2)
    nz = [i - 10240 for i in range(14336) if L[i] != 0.0]
    nz_big = [i - 10240 for i in range(14336) if abs(L[i]) > 1e-6]
    print(f"  FIR={ms:4.1f}ms ({int(ms*48):3d} taps): nz=[{min(nz)}, {max(nz)}] (cnt={len(nz)}), |h|>1e-6: [{min(nz_big)}, {max(nz_big)}]")
