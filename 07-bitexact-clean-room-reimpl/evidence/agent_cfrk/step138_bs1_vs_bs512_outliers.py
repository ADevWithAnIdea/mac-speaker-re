import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512
T_eff = u2f(0x3f353bd4)

p18_old = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()

print("Comparing bs=1 vs bs=512 on the worst outliers from step137:")
for t in [37, 56, 73, 75, 93, 97, 103, 110, 127]:
    vals = struct.unpack("<12ff", data[t*52:(t+1)*52])
    x = vals[:12]
    dd = abs(sum(p18_old[m] * x[m] for m in range(12)))
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = x[m]
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    o1   = oracle.run_box(box_lf, sig, 2, block_size=1,   overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])[2*(2*512+256)]
    o512 = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])[2*(2*512+256)]
    # Also run TP=0 with dd at bs=1 and bs=512!
    L0 = [0.0] * N; L0[2*512 + 205] = f32(dd)
    for k in range(230, 250): L0[2*512 + k] = 0.5
    sig0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
    t1   = oracle.run_box(box_lf, sig0, 2, block_size=1,   overrides=[(box_lf, 16, 0), (box_lf, 6, 0)])[2*(2*512+256)]
    t512 = oracle.run_box(box_lf, sig0, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 0)])[2*(2*512+256)]
    print(f"  t={t:3d}: bs=1 (o={hex(f2u(o1))} tp0(dd)={hex(f2u(t1))} du={f2u(o1)-f2u(t1):+2d}) | bs=512 (o={hex(f2u(o512))} tp0(dd)={hex(f2u(t512))} du={f2u(o512)-f2u(t512):+2d}) | o512-o1={f2u(o512)-f2u(o1):+2d}")
