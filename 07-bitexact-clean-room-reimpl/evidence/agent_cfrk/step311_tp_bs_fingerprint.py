import array, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
box = "ControlFreakLF"
ov_tp1 = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
ov_tp0 = [(box, 14, 1), (box, 16, 0), (box, 6, 0)]

with open(f"{SCRATCH}/tp_loud_in.f32", "rb") as f:
    x_ld = array.array("f"); x_ld.frombytes(f.read())
x_ld = x_ld[:2048]  # 1024 frames

for name, ov in [("TP=0 (control)", ov_tp0), ("TP=1 (loud)", ov_tp1)]:
    outs = {}
    for bs in [1, 2, 3, 4, 8, 15, 16, 512]:
        y = oracle.run_box(box, x_ld, 2, block_size=bs, overrides=ov)
        outs[bs] = [f2u(v) for v in y]
    print(f"=== {name} ===")
    for bs in [2, 3, 4, 8, 15, 16, 512]:
        d1 = sum(1 for a, b in zip(outs[bs], outs[1]) if a != b)
        d4 = sum(1 for a, b in zip(outs[bs], outs[4]) if a != b)
        d16 = sum(1 for a, b in zip(outs[bs], outs[16]) if a != b)
        print(f"  bs={bs:3d}: vs bs1={d1:4d} | vs bs4={d4:4d} | vs bs16={d16:4d}")

# Also check TP=1 on 1-imp x[100]=2.0 across bs=1..256!
x1 = array.array("f", [0.0] * (2 * 256)); x1[200] = 2.0
outs = {bs: [f2u(v) for v in oracle.run_box(box, x1, 2, block_size=bs, overrides=ov_tp1)] for bs in [1, 4, 16, 256]}
print("=== TP=1 1-imp (A=2.0) ===")
for bs in [4, 16, 256]:
    print(f"  bs={bs:3d}: vs bs1={sum(1 for a,b in zip(outs[bs], outs[1]) if a!=b)}")
