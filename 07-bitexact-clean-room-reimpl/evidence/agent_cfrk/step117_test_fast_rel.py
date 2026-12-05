import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

info = oracle.load_introspect("AID37_general")
box_info = next(b for b in info["boxes"] if b["name"] == box)
frel_id = next(p["id"] for p in box_info["params"] if p["name"] == "FastGainReleaseTime")
print(f"FastGainReleaseTime param id = {frel_id}")

print("=== Test 1: FastGainReleaseTime=4.0ms (L=24 unchanged), TP=0, single sample ratio=1.005 ===")
for off in [485, 486, 487, 488, 489]:
    L = [0.1] * (8 * 512)
    L[2*512 + off] = T_eff * 1.005
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0), (box, frel_id, 4.0)])
    def mg(blk, o0, o1):
        return min(out[2*(blk*512+o)] / L[blk*512+o-24] for o in range(o0, o1))
    g2, g3, g6 = mg(2, 0, 512), mg(3, 0, 200), mg(6, 0, 200)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else "drained"
    print(f"  frel=4ms off={off:3d}: g2={g2:.6f} g3={g3:.6f} g6s={g6:.6f} -> {st}")

print("\n=== Test 2: Does TP=1 wake up when delayed audio > T_eff (even if TP_in in blk 3 <= T_eff)? ===")
# Put tiny TP burst at off=440..443 (so g_hold < 1 at end of blk 2, g2 ~ 0.995)
# Wait: we want s at off=488 to NOT drop g2 below 0.99 in blk 2!
# In blk 2, if s = 0.7082 at off=488, single sample TP peak is ~0.7082*1.05? Wait, test s around 0.65..0.72 at off=488 on 0.0 bg with a negative neighbor to cancel TP overshoot!
# Wait: [ -0.2, +0.71, -0.2 ]? No, [-0.2, +0.71, -0.2] has huge high-freq content -> smaller or larger TP?
# Even simpler: put s at off=511 in TP=1? At off=511, 511 enters tp_hist of blk 3 too.
# Put a smooth 3-sample cosine lobe centered at off=488 with peak = s! Smooth low-freq lobe has TP ~= 1.084*s -> still > s!
# Wait: why not just use `off=487` vs `off=488` for a smooth low-freq peak of height `0.656` (raw < T_eff, TP = 0.711 > T_eff, so g2 = 0.995 > 0.99!)?
# At off=487 vs off=488, raw is 0.656 < T_eff in BOTH, and TP > T_eff only in block 2 (NOT block 3)!
# If Apple checks `max(|delayed|) > T_eff`, BOTH 487 and 488 will FREEZE!
# If Apple checks `peak_index >= 512 - L` (i.e., TP peak within last L samples of block 2!), then 487 will FREEZE and 488 will DRAIN!!
for peak_off in [480, 486, 487, 488, 489, 495, 500]:
    L = [0.0] * (8 * 512)
    # 9-sample Hanning bump centered at peak_off with amplitude 0.656 (raw < 0.708, TP ~ 0.711 > 0.708 -> g ~ 0.995)
    for k in range(-4, 5):
        L[2*512 + peak_off + k] = 0.656 * 0.5 * (1.0 + math.cos(math.pi * k / 5.0))
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    # Add small non-zero DC 0.05 in block 3 and block 6 start so we can read gain
    for i in range(3*512 - 24, 7*512):
        if L[i] == 0.0: L[i] = 0.05
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 1)])
    def mg(blk, o0, o1):
        return min(out[2*(blk*512+o)] / L[blk*512+o-24] for o in range(o0, o1) if abs(L[blk*512+o-24]) > 1e-3)
    g2, g3, g6 = mg(2, 460, 512), mg(3, 0, 100), mg(6, 0, 100)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else "drained"
    print(f"  TP=1 smooth bump raw=0.656@off={peak_off:3d}: g2={g2:.6f} g3={g3:.6f} g6s={g6:.6f} -> {st}")
