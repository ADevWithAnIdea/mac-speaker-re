"""Step 7: Fingerprint exact FFT convolver (M/S vs 2x2, Mute Effect/Direct, jump points vs FIR len, FFT size/API)."""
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

N = 14336

# 1. Check Mute Effect (8) and Mute Direct (9) and Bypass Mixer (30)
print("=== Parameter ablations at pos=10240 (bs=512) ===")
o_def = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512)
LL_def, RL_def = oracle.deinterleave(o_def, 2)

# Check LL + RL (Mid) and LL - RL (Side) in lags 0..511!
mid_nz = [(k, LL_def[10240+k] + RL_def[10240+k]) for k in range(512) if abs(LL_def[10240+k] + RL_def[10240+k]) > 0]
print(f"Default LL+RL: count={len(mid_nz)}, max_outside_10={max(abs(v) for k,v in mid_nz if k != 10):.3e}, at k=10: {LL_def[10250]+RL_def[10250]:.10f}")
print("Default LL+RL lags 0..15:", [f"{k}:{LL_def[10240+k]+RL_def[10240+k]:+.2e}" for k in range(16)])
print("Default LL+RL lags 94..104:", [f"{k}:{LL_def[10240+k]+RL_def[10240+k]:+.2e}" for k in range(94, 105)])

for label, ov in [
    ("MuteEffect=1", [("XTC", 8, 1.0)]),
    ("MuteDirect=1", [("XTC", 9, 1.0)]),
    ("BypassMixer=1", [("XTC", 30, 1.0)]),
    ("BypassXover=1", [("XTC", 2, 1.0)]),
    ("BypassFIRopt=1", [("XTC", 3, 1.0)]),
    ("Mix=100%", [("XTC", 18, 100.0), ("XTC", 20, 100.0)]),
    ("Mix=0%", [("XTC", 18, 0.0), ("XTC", 20, 0.0)]),
]:
    o = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512, overrides=ov)
    L, R = oracle.deinterleave(o, 2)
    nzL = [i - 10240 for i in range(N) if L[i] != 0.0]
    nzR = [i - 10240 for i in range(N) if R[i] != 0.0]
    print(f"  {label:15s}: nzL=[{min(nzL) if nzL else None}, {max(nzL) if nzL else None}] (cnt={len(nzL)}) | L[10]={L[10250]:+.7f} R[10]={R[10250]:+.7f} | L[0]={L[10240]:+.6e} R[0]={R[10240]:+.6e}")

# 2. Check MuteEffect + MuteDirect sum vs Default!
o_me = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512, overrides=[("XTC", 8, 1.0)])
o_md = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=512, overrides=[("XTC", 9, 1.0)])
Lme, Rme = oracle.deinterleave(o_me, 2)
Lmd, Rmd = oracle.deinterleave(o_md, 2)
sumL = array.array("f", [Lme[i] + Lmd[i] for i in range(N)])
sumR = array.array("f", [Rme[i] + Rmd[i] for i in range(N)])
print("\nMuteEffect + MuteDirect vs Default:")
print(" ", oracle.fmt_cmp("L", oracle.compare_f32(LL_def[10240:10240+512], sumL[10240:10240+512])))
print(" ", oracle.fmt_cmp("R", oracle.compare_f32(RL_def[10240:10240+512], sumR[10240:10240+512])))

# 3. Check jump point for FIR=1ms (48 taps), 2ms (96 taps), 4ms (192 taps), 8ms (384 taps) with bs=512!
print("\n=== Jump point sh (where max_nz jumps from 10751 to 11263) vs FIR length (bs=512) ===")
for ms in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
    # binary search sh in [0, 511]
    lo, hi = 0, 511
    while lo < hi:
        mid = (lo + hi) // 2
        o = oracle.run_box("XTC", make_impulse(N, 10240 + mid, ch=0), in_ch=2, block_size=512, overrides=[("XTC", 12, ms)])
        L, _ = oracle.deinterleave(o, 2)
        mx = max(i for i in range(N) if L[i] != 0.0)
        if mx > 10751:
            hi = mid
        else:
            lo = mid + 1
    print(f"  FIR={ms:4.1f}ms ({int(round(ms*48)):3d} taps): first spill sh={lo:3d} -> history = 512 - sh = {512 - lo:3d}")

# 4. Also check bs=1 span vs FIR length!
print("\n=== bs=1 impulse span vs FIR length ===")
for ms in [1.0, 2.0, 3.0, 4.0]:
    o = oracle.run_box("XTC", make_impulse(N, 10240, ch=0), in_ch=2, block_size=1, overrides=[("XTC", 12, ms)])
    L, _ = oracle.deinterleave(o, 2)
    nz = [i - 10240 for i in range(N) if L[i] != 0.0]
    print(f"  FIR={ms:4.1f}ms ({int(round(ms*48)):3d} taps): bs=1 rel_nz=[{min(nz)}, {max(nz)}] span={max(nz)-min(nz)+1}")
