import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

box = "ControlFreakHF"
N = 64
imp = array.array("f", [0.0] * (N * 2))
imp[0] = 1.0

o1 = oracle.run_box(box, imp, 2, block_size=1, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])
o2 = oracle.run_box(box, imp, 2, block_size=2, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])
o4 = oracle.run_box(box, imp, 2, block_size=4, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])

# Exact bilinear Butter2 @ 1000 Hz
K = math.tan(math.pi * 1000.0 / 48000.0)
q = 1.0 / math.sqrt(2.0)
norm = 1.0 / (1.0 + K / q + K * K)
b0, b1, b2 = norm, -2.0 * norm, norm
a1, a2 = 2.0 * (K * K - 1.0) * norm, (1.0 - K / q + K * K) * norm
print(f"Bilinear Butter2 @ 1000 Hz (double): b0={b0:.10f} b1={b1:.10f} b2={b2:.10f} a1={a1:.10f} a2={a2:.10f}")

# Compute ideal float64 impulse response
z1 = z2 = 0.0
ideal = []
for i in range(N):
    x = 1.0 if i == 0 else 0.0
    y = b0 * x + z1
    z1 = b1 * x - a1 * y + z2
    z2 = b2 * x - a2 * y
    ideal.append(y)

print("\n=== HPF @ 1000 Hz: bs=1 vs bs=2 vs ideal float64 ===")
for i in range(20):
    v1, v2, idf = o1[2*i], o2[2*i], f32(ideal[i])
    u1, u2, uid = f2u(v1), f2u(v2), f2u(idf)
    print(f"  i={i:2d}: bs1={v1:+.9f} ({hex(u1)}, vs_id={u1-uid:+3d}) | bs2={v2:+.9f} ({hex(u2)}, vs_id={u2-uid:+3d}) | bs2-bs1={u2-u1:+3d}")

# ALSO check if L and R interact! Run L=imp[0]=1.0, R=imp[0]=0.0 vs L=imp[0]=1.0, R=imp[0]=0.5!
imp_st = array.array("f", [0.0] * (N * 2))
imp_st[0] = 1.0; imp_st[1] = 0.5
o2_st = oracle.run_box(box, imp_st, 2, block_size=2, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])
nd_lr = sum(1 for i in range(N) if o2_st[2*i] != o2[2*i])
print(f"\n  L/R independence check: {nd_lr} diffs on L when R=0.5")

# Check imp at frame 1 (odd!) with bs=2 vs bs=1!
imp1 = array.array("f", [0.0] * (N * 2))
imp1[2] = 1.0
o1_s = oracle.run_box(box, imp1, 2, block_size=1, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])
o2_s = oracle.run_box(box, imp1, 2, block_size=2, overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 1000.0)])
nd_shift2 = sum(1 for i in range(N-1) if o2[2*i] != o2_s[2*(i+1)])
nd_shift1 = sum(1 for i in range(N-1) if o1[2*i] != o1_s[2*(i+1)])
print(f"  Shift invariance imp@0 vs imp@1: bs=1 diffs={nd_shift1}, bs=2 diffs={nd_shift2}")
