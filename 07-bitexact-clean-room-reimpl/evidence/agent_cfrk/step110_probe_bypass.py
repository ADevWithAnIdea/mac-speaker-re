import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))  # ~0.70794414
print(f"T_eff = {T_eff:.8f}")

def run_probe(name, tp, blk2_sig, blk3_amp=0.1, blk6_amp=0.9):
    # 8 blocks of 512 frames = 4096 frames
    # blocks 0, 1: quiet 0.1
    # block 2: quiet 0.1 except last 20 samples set to blk2_sig
    # blocks 3, 4, 5: constant blk3_amp
    # block 6: constant blk3_amp except off=400..420 = blk6_amp (wake up!)
    # block 7: quiet 0.1
    N = 8 * 512
    L = [0.1] * N
    R = [0.1] * N
    # Place blk2_sig ending at sample 2*512 + 505
    start = 2 * 512 + 505 - len(blk2_sig)
    for k, v in enumerate(blk2_sig):
        L[start + k] = v
        R[start + k] = v
    for b in (3, 4, 5):
        for i in range(b * 512, (b + 1) * 512):
            L[i] = blk3_amp
            R[i] = blk3_amp
    for i in range(6 * 512, 7 * 512):
        L[i] = blk3_amp
        R[i] = blk3_amp
    for i in range(6 * 512 + 400, 6 * 512 + 420):
        L[i] = blk6_amp
        R[i] = blk6_amp

    sig = oracle.interleave([array.array("f", L), array.array("f", R)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, tp)])
    # Measure min gain in block 2 (off 480..511), block 3 (off 0..100), block 6 (off 0..100)
    def min_g(blk, off0, off1):
        mg = 10.0
        for off in range(off0, off1):
            f = blk * 512 + off
            inp = L[f - 24]
            if abs(inp) > 1e-4:
                g = out[2 * f] / inp
                if g < mg:
                    mg = g
        return mg
    g2 = min_g(2, 480, 512)
    g3 = min_g(3, 0, 100)
    g6 = min_g(6, 0, 100)
    frozen = (g3 > 0.99999 and g6 < 0.9999)
    print(f"  {name:42s}: g_blk2={g2:.6f}  g_blk3={g3:.6f}  g_blk6_start={g6:.6f}  {'FROZEN!' if frozen else 'drained'}")

print("\n=== Test 1: TP=0, raw peak slightly above T_eff ===")
for ratio in [1.001, 1.005, 1.01, 1.02, 1.05, 1.2]:
    a = T_eff * ratio
    run_probe(f"TP=0 raw={ratio:.3f}*T ({a:.4f})", 0, [a]*4)

print("\n=== Test 2: TP=1, raw peak slightly above T_eff (DC pulse) ===")
for ratio in [1.001, 1.005, 1.01, 1.02, 1.05, 1.2]:
    a = T_eff * ratio
    run_probe(f"TP=1 raw={ratio:.3f}*T ({a:.4f})", 1, [a]*4)

print("\n=== Test 3: TP=1, intersample peak (raw < T_eff, TP > T_eff) ===")
# [+a, +a, -a, -a] -> intersample peak is ~1.414*a!
for a in [0.55, 0.60, 0.65, 0.68, 0.70, 0.707, 0.709, 0.72]:
    run_probe(f"TP=1 intersample a={a:.3f} (pk_tp~{1.41*a:.3f})", 1, [-a, a, a, -a, -a, a, a, -a])

print("\n=== Test 4: TP=1, intersample a=0.65, sweep blk3_amp ===")
for b3 in [0.05, 0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.68, 0.70, 0.707, 0.709]:
    run_probe(f"TP=1 a=0.65 blk3_amp={b3:.3f}", 1, [-0.65, 0.65, 0.65, -0.65], blk3_amp=b3)
