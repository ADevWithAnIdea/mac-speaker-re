import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
box = "ControlFreakHF"
ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 40.0), (box, 19, 0.0)]

# Save broadband flav=0 at bs=1, 4, 16, 512 for C comparison
x = array.array("f", [0.0] * (2 * 512))
for i in range(512):
    v = 0.2 * math.sin(2*math.pi*1000.0*i/48000.0) + 0.15 * math.sin(2*math.pi*7321.0*i/48000.0) + 0.1 * math.cos(2*math.pi*15111.0*i/48000.0)
    x[2*i] = v
    x[2*i+1] = v * 0.7

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
with open(f"{SCRATCH}/os1_broad_in.f32", "wb") as f:
    array.array("f", x[0::2]).tofile(f)

outs = {}
for bs in [1, 4, 16]:
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov)
    ch0 = array.array("f", y[0::2])
    outs[bs] = ch0
    with open(f"{SCRATCH}/os1_broad_bs{bs}.f32", "wb") as f:
        ch0.tofile(f)

# Check which sample indices mod 4, mod 8, mod 16 differ between bs=4 and bs=1!
d4 = [i for i in range(512) if f2u(outs[4][i]) != f2u(outs[1][i])]
d16 = [i for i in range(512) if f2u(outs[16][i]) != f2u(outs[1][i])]
d16_4 = [i for i in range(512) if f2u(outs[16][i]) != f2u(outs[4][i])]
print(f"broad d4={len(d4)}, first 20: {d4[:20]}")
print(f"broad d4 mod 4 hist: {[sum(1 for i in d4 if i%4==r) for r in range(4)]}")
print(f"broad d16={len(d16)}, first 20: {d16[:20]}")
print(f"broad d16 mod 4 hist: {[sum(1 for i in d16 if i%4==r) for r in range(4)]}")

# Also test: what if input has ONLY 1 impulse at frame 100, and we look at y0[0..48] with flav=0?
# Wait: what if input has 2 impulses spaced by k = 1..30? At what spacing k does bs=4 or bs=16 first trigger?!
print("\n=== 2-impulse spacing test: x[100]=1.0, x[100+k]=0.7 ===")
for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 23, 24, 25]:
    x2 = array.array("f", [0.0] * (2 * 256))
    x2[2*100] = 0.5; x2[2*(100+k)] = 0.35
    y1 = [f2u(v) for v in oracle.run_box(box, x2, 2, block_size=1, overrides=ov)[0::2]]
    y4 = [f2u(v) for v in oracle.run_box(box, x2, 2, block_size=4, overrides=ov)[0::2]]
    y16 = [f2u(v) for v in oracle.run_box(box, x2, 2, block_size=16, overrides=ov)[0::2]]
    dd4 = [i for i in range(256) if y4[i] != y1[i]]
    dd16 = [i for i in range(256) if y16[i] != y1[i]]
    if dd4 or dd16:
        print(f"  k={k:2d}: d4={len(dd4)} {dd4[:5]} | d16={len(dd16)} {dd16[:5]}")
print("Done spacing test.")
