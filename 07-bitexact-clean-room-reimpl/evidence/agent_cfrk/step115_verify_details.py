import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

# Find Lookahead param id
info = oracle.load_introspect("AID37_general")
box_info = next(b for b in info["boxes"] if b["name"] == box)
la_id = next(p["id"] for p in box_info["params"] if p["name"] == "Lookahead")
print(f"Lookahead param id = {la_id}")

print("=== Detail A: Lookahead=1.0ms (L=48), TP=0, single sample ratio=1.005 ===")
for off in [460, 462, 463, 464, 465, 487, 488]:
    L = [0.1] * (8 * 512)
    L[2*512 + off] = T_eff * 1.005
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0), (box, la_id, 1.0)])
    def mg(blk, o0, o1):
        m = 10.0
        for o in range(o0, o1):
            f = blk * 512 + o
            g = out[2 * f] / L[f - 48]
            if g < m: m = g
        return m
    g2, g3, g6 = mg(2, 0, 512), mg(3, 0, 120), mg(6, 0, 120)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else "drained"
    print(f"  L=48 off={off:3d} (512-off={512-off:2d}): g2={g2:.6f} g3={g3:.6f} g6s={g6:.6f} -> {st}")

print("\n=== Detail A2: Why did TP=0 off=488 drain? Check if delayed audio OR g_hold OR what! ===")
# Put a peak in block 2 at off=488, L=24, TP=0, and check if block 3 runs ONLY when delayed audio > T_eff
# Wait: what if we put a peak at off=488 with ratio=1.005, and check block 4 (not block 3)?
# In block 3, min_g = 0.995 >= 0.99! So does block 4 run or bypass?!
L = [0.1234567] * (8 * 512)
L[2*512 + 488] = T_eff * 1.005
sig = oracle.interleave([array.array("f", L), array.array("f", L)])
out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])
for b in range(6):
    neq = sum(1 for o in range(512) if (b*512+o) >= 24 and out[2*(b*512+o)] != sig[2*(b*512+o-24)])
    mg = min((out[2*(b*512+o)] / sig[2*(b*512+o-24)] for o in range(512) if (b*512+o) >= 24), default=1.0)
    print(f"  off=488 blk {b}: neq={neq:3d}/512  min_g={mg:.6f}")

print("\n=== Detail D: Block-size dependence (bs=128, 256, 512, 1024) of idle tail count ===")
for bs in [128, 256, 512, 1024]:
    N = 12 * bs
    L = [0.1234567] * N
    # big spike at start of block 5 (after initial idle blocks have settled)
    L[5*bs + 10] = 1.0
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=bs, overrides=[(box, 16, 0), (box, 6, 0)])
    flags = []
    for b in range(12):
        neq = sum(1 for o in range(bs) if (b*bs+o) >= 24 and out[2*(b*bs+o)] != sig[2*(b*bs+o-24)])
        flags.append(f"b{b}:{neq}")
    print(f"  bs={bs:4d}: " + " ".join(flags))

print("\n=== Detail E: What if bs=256 and spike is at end of block 4 (off=250) with ratio=1.005? ===")
for off in [220, 230, 231, 232, 233, 240]:
    bs = 256
    L = [0.1] * (12 * bs)
    L[5*bs + off] = T_eff * 1.005
    for i in range(9*bs + 100, 9*bs + 120): L[i] = 0.95
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=bs, overrides=[(box, 16, 0), (box, 6, 0)])
    def mg(blk, o0, o1):
        return min(out[2*(blk*bs+o)] / L[blk*bs+o-24] for o in range(o0, o1))
    g5, g6, g9 = mg(5, 0, bs), mg(6, 0, 100), mg(9, 0, 100)
    st = "FROZEN" if (g6 > 0.99999 and g9 < 0.9999) else "drained"
    print(f"  bs=256 off={off:3d} (256-off={256-off:2d}): g5={g5:.6f} g6={g6:.6f} g9s={g9:.6f} -> {st}")
