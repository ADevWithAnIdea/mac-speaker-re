import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
with open(f"{SCRATCH}/tp_loud_in.f32", "rb") as f:
    x_ld = array.array("f"); x_ld.frombytes(f.read())
x = x_ld[:200]  # 100 frames

box = "ControlFreakLF"
ov1 = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
ov0 = [(box, 14, 1), (box, 16, 0), (box, 6, 0)]
r1 = oracle.run_box(box, x, 2, block_size=1, overrides=ov1)
r4 = oracle.run_box(box, x, 2, block_size=4, overrides=ov1)
r16 = oracle.run_box(box, x, 2, block_size=16, overrides=ov1)
r0_1 = oracle.run_box(box, x, 2, block_size=1, overrides=ov0)
r0_16 = oracle.run_box(box, x, 2, block_size=16, overrides=ov0)

print("fr |    xL[fr]    xR[fr] |  TP0_bs1   TP0_bs16 |  TP1_bs1   TP1_bs4   TP1_bs16 | g_sm1=r1/xL[fr-24]")
for fr in range(24, 42):
    xL, xR = x[2*fr], x[2*fr+1]
    xd = x[2*(fr-24)]
    g1 = r1[2*fr] / xd if abs(xd) > 1e-6 else 0.0
    g16 = r16[2*fr] / xd if abs(xd) > 1e-6 else 0.0
    d0 = "DIFF" if f2u(r0_1[2*fr]) != f2u(r0_16[2*fr]) else "    "
    d4 = f"{f2u(r4[2*fr])-f2u(r1[2*fr]):+d}"
    d16 = f"{f2u(r16[2*fr])-f2u(r1[2*fr]):+d}"
    print(f"{fr:2d} | {xL:+.6f} {xR:+.6f} | {d0} | 0x{f2u(r1[2*fr]):08x} d4={d4:>3s} d16={d16:>3s} | g1={g1:.9f} g16={g16:.9f}")

print("\nInput frames 0..25:")
for fr in range(26):
    print(f"  x[{fr:2d}]: L={x[2*fr]:+.7f}  R={x[2*fr+1]:+.7f}")
