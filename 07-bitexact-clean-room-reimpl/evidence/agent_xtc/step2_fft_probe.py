"""Step 2: Deep dive into FFT block convolution, block-size dependence, and steady-state IR."""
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

# 1. Check impulse at 5120, 5632, 6144, 10240, 10752, 20480 with bs=512
N = 22528
print("=== Impulse shift by multiples of 512 (bs=512) ===")
ref_o = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512)
ref_L, ref_R = oracle.deinterleave(ref_o, 2)
hL_10240 = ref_L[10240:10240+512]
hR_10240 = ref_R[10240:10240+512]

for pos in [4096, 4608, 5120, 5632, 6144, 10240, 10752, 20480]:
    o = oracle.run_box("XTC", make_impulse(N, pos, ch=0), in_ch=2, block_size=512)
    L, R = oracle.deinterleave(o, 2)
    cL = oracle.compare_f32(hL_10240, L[pos:pos+512])
    cR = oracle.compare_f32(hR_10240, R[pos:pos+512])
    nz_L = [i - pos for i in range(N) if L[i] != 0.0]
    print(f"  pos={pos:5d}: nz=[{min(nz_L)}, {max(nz_L)}] (cnt={len(nz_L)}) | vs 10240 LL: diffs={cL['diffs']} max_ulp={cL['max_ulp']} max_abs={cL['max_abs']:.2e} | RL: diffs={cR['diffs']} max_ulp={cR['max_ulp']}")

# 2. Check impulse at 10240 across block sizes bs = 1, 16, 64, 128, 256, 512, 1024
print("\n=== Impulse at 10240 across block sizes ===")
for bs in [1, 16, 64, 128, 256, 512, 1024]:
    o = oracle.run_box("XTC", make_impulse(12288, 10240, ch=0), in_ch=2, block_size=bs)
    L, R = oracle.deinterleave(o, 2)
    nz_L = [i - 10240 for i in range(12288) if L[i] != 0.0]
    c96L = oracle.compare_f32(hL_10240[:96], L[10240:10240+96])
    c96R = oracle.compare_f32(hR_10240[:96], R[10240:10240+96])
    print(f"  bs={bs:4d}: nz=[{min(nz_L):4d}, {max(nz_L):4d}] (cnt={len(nz_L):4d}) | 0..95 LL: diffs={c96L['diffs']} max_ulp={c96L['max_ulp']} max_abs={c96L['max_abs']:.2e} | RL: diffs={c96R['diffs']} max_ulp={c96R['max_ulp']}")

# 3. Check where the 4.53e-4 diff between bs=256 and bs=512 is on system_sounds!
sys_in_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
x_full = oracle.read_f32(sys_in_path)[:16384 * 2]
y512 = oracle.run_box("XTC", x_full, in_ch=2, block_size=512)
y256 = oracle.run_box("XTC", x_full, in_ch=2, block_size=256)
y128 = oracle.run_box("XTC", x_full, in_ch=2, block_size=128)
y64  = oracle.run_box("XTC", x_full, in_ch=2, block_size=64)
y1024 = oracle.run_box("XTC", x_full, in_ch=2, block_size=1024)

print("\n=== Cross-comparison of block sizes on system_sounds frames 5120..16383 ===")
for name, a, b in [
    ("64 vs 128", y64, y128),
    ("128 vs 256", y128, y256),
    ("256 vs 512", y256, y512),
    ("512 vs 1024", y512, y1024),
    ("256 vs 1024", y256, y1024),
]:
    print(" ", oracle.fmt_cmp(name, oracle.compare_f32(a[5120*2:], b[5120*2:])))

# Locate worst diffs between y256 and y512 in 5120..16383
print("\nTop 10 diffs between bs=256 and bs=512 in frames 5120..16383:")
diffs = []
for f in range(5120, 16384):
    dL = abs(y512[f*2] - y256[f*2])
    dR = abs(y512[f*2+1] - y256[f*2+1])
    d = max(dL, dR)
    if d > 1e-5:
        diffs.append((d, f, f % 512, f % 256, y512[f*2], y256[f*2]))
diffs.sort(reverse=True)
print(f"Total frames with diff > 1e-5: {len(diffs)}")
for item in diffs[:15]:
    print(f"  d={item[0]:.3e} frame={item[1]} (mod512={item[2]:3d}, mod256={item[3]:3d}) y512={item[4]:+.6f} y256={item[5]:+.6f}")
# Print histogram of frame % 512 for diffs > 1e-5
mods = sorted(set(item[2] for item in diffs))
print(f"Distinct frame%512 with diff > 1e-5: min={min(mods) if mods else None}, max={max(mods) if mods else None}, count={len(mods)}")
