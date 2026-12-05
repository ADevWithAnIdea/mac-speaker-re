import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

print("=== Test 1: TP=1 at off=488, sweep single-sample `a` across T_eff (with g2_min > 0.99!) ===")
# Put background 0.05, single sample `a` at off=488 (so raw=a, TP overshoot on single sample is ~0.95*a or ~1.0*a?)
# Wait: for a single sample on 0.05 bg, max phase of TP FIR is ~0.95*a, so TP < raw!
# To have TP > T_eff while raw < T_eff, put [-a, +a, +a, -a] ending at off=489?
# Wait: if we put a tiny TP burst at off=460 (to make g_inst < 1 and g2_min = 0.995 > 0.99!)
# AND a SINGLE sample `s` at off=488 (which ONLY appears in oL[0] of block 3, NOT in tp_hist of block 3!):
for s in [0.60, 0.65, 0.70, 0.707, 0.7079, 0.7080, 0.709, 0.715]:
    L = [0.05] * (8 * 512)
    # tiny TP burst at off=450..453 -> causes slight limiting (~0.994) that finishes in block 2? Wait, hold is 74 so 450+74=524>512!
    # So g_hold is STILL < 1 at end of block 2, and g2_min ~ 0.994 > 0.99!
    for k, v in enumerate([-0.402, 0.402, 0.402, -0.402]):
        L[2*512 + 450 + k] = v
    L[2*512 + 488] = s
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 1)])
    def mg(blk, o0, o1):
        return min(out[2*(blk*512+o)] / L[blk*512+o-24] for o in range(o0, o1) if abs(L[blk*512+o-24]) > 1e-3)
    g2, g3, g6 = mg(2, 440, 512), mg(3, 0, 80), mg(6, 0, 80)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else "drained"
    print(f"  TP=1 s@488={s:.4f} (s/T={s/T_eff:.5f}): g2={g2:.6f} g3={g3:.6f} g6s={g6:.6f} -> {st}")

print("\n=== Test 2: Exact float32 threshold around 0.99f (TP=0, single sample at off=450) ===")
# For TP=0, single sample a at off=450 -> g_hold = T_eff / a for 74 samples (450..523), so g2_min = T_eff / a!
# Check exact transition around g2_min = 0.99f!
for g_target in [0.989990, 0.989998, 0.989999, 0.9899995, 0.9900000, 0.9900005, 0.990001, 0.990010]:
    a = T_eff / g_target
    L = [0.1] * (8 * 512)
    L[2*512 + 450] = a
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])
    def mg(blk, o0, o1):
        return min(out[2*(blk*512+o)] / L[blk*512+o-24] for o in range(o0, o1))
    g2, g3, g6 = mg(2, 440, 512), mg(3, 0, 80), mg(6, 0, 80)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else "drained"
    print(f"  TP=0 g_target={g_target:.7f}: g2={g2:.8f} g3={g3:.8f} g6s={g6:.8f} -> {st}")
