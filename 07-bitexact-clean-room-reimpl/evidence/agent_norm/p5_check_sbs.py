import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# Filter 1 kHz sine through exact BS.1770 Stage 1 + 80 Hz Butterworth HPF
n = 512
x = [math.sin(2.0 * math.pi * 1000.0 * i / SR) for i in range(n)]

def biquad_run(x, b0, b1, b2, a1, a2):
    z1 = z2 = 0.0
    y = []
    for xi in x:
        out = b0 * xi + z1
        z1 = b1 * xi - a1 * out + z2
        z2 = b2 * xi - a2 * out
        y.append(out)
    return y

t = biquad_run(x, 1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585)
k = math.tan(math.pi * 80.0 / SR)
nrm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
w = biquad_run(t, nrm, -2*nrm, nrm, 2*(k*k - 1)*nrm, (1 - math.sqrt(2.0)*k + k*k)*nrm)
p = [wi * wi for wi in w]

# Test Model A: sample-by-sample 1-pole LPF (tau=30ms) on p[i]
a1 = math.exp(-1.0 / (SR * 0.030))
pf = 0.0
L_sbs = []
for i in range(n):
    pf = a1 * pf + (1.0 - a1) * p[i]
    L_sbs.append(10.0 * math.log10(max(pf, 1e-18)) - 8.0)

# Test Model B: block-mean power over each bs, then 1-pole with alpha = exp(-bs/(SR*0.030))
print("=== COMPARE MODEL A (sample-by-sample) AT 64, 128, 192, 256, 320, 384, 448, 511 ===")
for idx in (63, 64, 127, 128, 191, 192, 255, 256, 319, 320, 383, 384, 447, 448, 511):
    print(f"  idx={idx:3d}: L_sbs={L_sbs[idx]:10.5f}")

# Test Model C: what if p_fast is a 1st-order LPF run block-by-block where each render call of size bs
# takes the MEAN power over bs (or something), OR what if the 64-sample decimator takes max / mean / sample?
print("\n=== CHECK bs=64 AND bs=32 ON 1 kHz: EXACT u OF EVERY BLOCK ===")
for bs in (16, 32, 64, 128):
    nn = 512
    xx = array.array("f", [0.0] * (2 * nn))
    for i in range(nn):
        xx[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        xx[2 * i + 1] = DC_PROBE
    ref = oracle.run_box("Norm", xx, 2, block_size=bs, overrides=[("Norm", 6, 0.0), ("Norm", 28, -30.0)])
    print(f"\n  bs={bs}:")
    for b in range(nn // bs):
        i0 = b * bs
        # use last two samples of block to get exact u for that block!
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L = inv_curve(20.0 * math.log10(u))
        print(f"    blk {b:2d} [{i0:3d}..{i0+bs-1:3d}]: L_ref={L:10.5f}")
