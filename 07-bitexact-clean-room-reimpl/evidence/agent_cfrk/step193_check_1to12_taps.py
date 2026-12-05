import array, struct, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
box = "ControlFreakLF"
N = 4 * 512
data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
x37 = list(struct.unpack("<12ff", data[37*52:38*52])[:12])

def run_test(name, xvec):
    outs = {}
    for label, bs, pos in [("bs1@205", 1, 205), ("bs512@205", 512, 205), ("bs512@212", 512, 212)]:
        L = [0.0] * N
        for m in range(12): L[2*512 + pos - m] = xvec[m]
        for k in range(245, 255): L[2*512 + k] = 0.5
        sig = oracle.interleave([array.array("f", L), array.array("f", L)])
        out = oracle.run_box(box, sig, 2, block_size=bs, overrides=[(box, 16, 0), (box, 6, 1)])
        outs[label] = f2u(out[2*(2*512 + 272)])
    # Also check TP=0 with same peak? No, just compare bs1 vs 512@205 vs 512@212!
    # Wait: at bs=1, w_hs vDSP_conv at 272 differs from bs=512! Check TP=0 at bs=1 vs bs=512@272 FIRST!
    print(f"{name:18s}: bs1@205={outs['bs1@205']:08x}  512@205={outs['bs512@205']:08x}  512@212={outs['bs512@212']:08x} | 1-205={outs['bs1@205']-outs['bs512@205']:+d}  212-205={outs['bs512@212']-outs['bs512@205']:+d}")

# Baseline TP=0 check!
for label, bs, pos in [("bs1@205", 1, 205), ("bs512@205", 512, 205), ("bs512@212", 512, 212)]:
    L = [0.0] * N; L[2*512 + pos] = 1.45
    for k in range(245, 255): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=bs, overrides=[(box, 16, 0), (box, 6, 0)])
    print(f"TP=0 baseline {label:10s}: {f2u(out[2*(2*512+272)]):08x}")

for name, mask in [
    ("1-tap {5}", [5]),
    ("2-tap {5,6}", [5,6]),
    ("2-tap {4,5}", [4,5]),
    ("3-tap {4,5,6}", [4,5,6]),
    ("4-tap {4,5,6,7}", [4,5,6,7]),
    ("6-tap {3..8}", [3,4,5,6,7,8]),
    ("12-tap FULL", list(range(12))),
]:
    xv = [x37[m] if m in mask else 0.0 for m in range(12)]
    run_test(name, xv)
