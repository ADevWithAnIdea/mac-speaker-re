"""Step 1: Steady-state FIR extraction, shift invariance, block-size invariance, convolution primitive ID."""
import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

def make_impulse(n_frames, pos, ch=0, amp=1.0):
    buf = array.array("f", [0.0]) * (n_frames * 2)
    buf[pos * 2 + ch] = amp
    return buf

# 1. Extract impulse responses at frame 5120 for L and R
N = 7168
out_L = oracle.run_box("XTC", make_impulse(N, 5120, ch=0), in_ch=2, block_size=512)
out_R = oracle.run_box("XTC", make_impulse(N, 5120, ch=1), in_ch=2, block_size=512)

LL, RL = oracle.deinterleave(out_L, 2)
LR, RR = oracle.deinterleave(out_R, 2)

# Check non-zero support
nz_LL = [i - 5120 for i in range(N) if LL[i] != 0.0]
nz_RL = [i - 5120 for i in range(N) if RL[i] != 0.0]
nz_LR = [i - 5120 for i in range(N) if LR[i] != 0.0]
nz_RR = [i - 5120 for i in range(N) if RR[i] != 0.0]
print(f"Non-zero lags LL: min={min(nz_LL)}, max={max(nz_LL)}, count={len(nz_LL)}")
print(f"Non-zero lags RL: min={min(nz_RL)}, max={max(nz_RL)}, count={len(nz_RL)}")
print(f"Non-zero lags LR: min={min(nz_LR)}, max={max(nz_LR)}, count={len(nz_LR)}")
print(f"Non-zero lags RR: min={min(nz_RR)}, max={max(nz_RR)}, count={len(nz_RR)}")

# Check symmetry bit-exactness
print(oracle.fmt_cmp("LL vs RR", oracle.compare_f32(LL, RR)))
print(oracle.fmt_cmp("RL vs LR", oracle.compare_f32(RL, LR)))

# Print first 20 and last 10 lags of LL and RL
print("\nFirst 16 lags of h_LL and h_RL:")
for k in range(16):
    print(f"  k={k:2d}: LL={LL[5120+k]:+.9e}  RL={RL[5120+k]:+.9e}")
print("\nLags 88..104 of h_LL and h_RL:")
for k in range(88, 105):
    print(f"  k={k:3d}: LL={LL[5120+k]:+.9e}  RL={RL[5120+k]:+.9e}")

# 2. Shift invariance at 5120 + sh
print("\n=== Shift invariance at 5120 + sh (bs=512) ===")
h_LL_ref = LL[5120:5120+256]
h_RL_ref = RL[5120:5120+256]
for sh in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    o = oracle.run_box("XTC", make_impulse(N, 5120 + sh, ch=0), in_ch=2, block_size=512)
    l_ch, r_ch = oracle.deinterleave(o, 2)
    cL = oracle.compare_f32(h_LL_ref, l_ch[5120+sh:5120+sh+256])
    cR = oracle.compare_f32(h_RL_ref, r_ch[5120+sh:5120+sh+256])
    # Also check if any nonzero outside [5120+sh, 5120+sh+256)
    pre_nz = sum(1 for i in range(5120+sh) if l_ch[i] != 0.0 or r_ch[i] != 0.0)
    post_nz = sum(1 for i in range(5120+sh+256, N) if l_ch[i] != 0.0 or r_ch[i] != 0.0)
    print(f"  sh={sh:3d}: LL exact={cL['exact']} diffs={cL['diffs']} max_ulp={cL['max_ulp']} | RL exact={cR['exact']} diffs={cR['diffs']} max_ulp={cR['max_ulp']} | pre_nz={pre_nz} post_nz={post_nz}")

# 3. Block-size invariance on real audio (system_sounds)
sys_in_path = oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32"
if not sys_in_path.exists():
    # find available f32
    print("03_Tone1.f32 not found, listing system_sounds_v100_Poff")
    for p in sorted((oracle.CAPTURES_DIR / "system_sounds_v100_Poff").iterdir()):
        print(" ", p.name)
else:
    x_full = oracle.read_f32(sys_in_path)
    # Test first 16384 frames across block sizes
    M = 16384
    x_sub = x_full[:M * 2]
    print(f"\n=== Block-size invariance on system_sounds (03_Tone1.f32, {M} frames) ===")
    ref512 = oracle.run_box("XTC", x_sub, in_ch=2, block_size=512)
    for bs in [1, 4, 8, 16, 64, 128, 256]:
        y = oracle.run_box("XTC", x_sub, in_ch=2, block_size=bs)
        c_all = oracle.compare_f32(ref512, y)
        c_start = oracle.compare_f32(ref512[:5120*2], y[:5120*2])
        c_steady = oracle.compare_f32(ref512[5120*2:], y[5120*2:])
        print(f"  bs={bs:3d} vs 512:")
        print(f"    all:    {oracle.fmt_cmp('', c_all)}")
        print(f"    0..5119:{oracle.fmt_cmp('', c_start)}")
        print(f"    5120+:  {oracle.fmt_cmp('', c_steady)}")
