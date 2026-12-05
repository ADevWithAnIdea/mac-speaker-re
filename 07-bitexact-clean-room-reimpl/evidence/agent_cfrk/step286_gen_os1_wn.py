import array, random, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
box = "ControlFreakHF"
ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 40.0), (box, 19, 0.0)]

rng = random.Random(12345)
N = 1024
x = array.array("f", [0.0] * (2 * N))
for i in range(N):
    # small amplitude (< 0.3) so 2x signal NEVER clips at +/- 1.0!
    x[2*i] = rng.uniform(-0.25, 0.25)
    x[2*i+1] = rng.uniform(-0.25, 0.25)

with open(f"{SCRATCH}/os1_wn_in.f32", "wb") as f:
    array.array("f", x[0::2]).tofile(f)

outs = {}
for bs in [1, 2, 3, 4, 8, 16, 512]:
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
    ch0 = array.array("f", y[0::2])
    outs[bs] = ch0
    if bs in (1, 4, 16):
        with open(f"{SCRATCH}/os1_wn_bs{bs}.f32", "wb") as f:
            ch0.tofile(f)

def f2u(v): return struct.unpack("<I", struct.pack("<f", v))[0]
for bs in [2, 3, 4, 8, 16, 512]:
    d1 = sum(1 for i in range(24, N) if f2u(outs[bs][i]) != f2u(outs[1][i]))
    d4 = sum(1 for i in range(24, N) if f2u(outs[bs][i]) != f2u(outs[4][i]))
    d16 = sum(1 for i in range(24, N) if f2u(outs[bs][i]) != f2u(outs[16][i]))
    print(f"WN bs={bs:3d}: vs bs1={d1:4d} | vs bs4={d4:4d} | vs bs16={d16:4d}")

# Also save exact impulse response y0[0..48] (x[100] = 0.5, bs=1)
xi = array.array("f", [0.0] * (2 * 200))
xi[2*100] = 0.5
yi = oracle.run_box(box, xi, 2, block_size=1, overrides=ov)
y0 = array.array("f", [yi[2*(100+m)] * 2.0 for m in range(49)])
with open(f"{SCRATCH}/os1_imp_y0.f32", "wb") as f:
    y0.tofile(f)
print(f"Saved os1_wn and os1_imp_y0 (y0[24]={y0[24]:.10f})")
