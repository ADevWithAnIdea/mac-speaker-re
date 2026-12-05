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

# Probe: impulse at k_imp in [0..64] with bs=1, bs=16, bs=32, bs=64, bs=128
# Measure L at the block containing sample 64 (i.e. sample 64..64+bs-1, or 0..127 for bs=128)
print("=== IMPULSE RESPONSE OF DETECTOR AT samp=64 ACROSS bs = 1, 16, 32, 64, 128 ===")
print(f"{'k_imp':>5s} | {'bs=1':>10s} {'bs=16':>10s} {'bs=32':>10s} {'bs=64':>10s} {'bs=128':>10s}")
for k_imp in (0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 47, 48, 62, 63, 64, 65):
    row = []
    for bs in (1, 16, 32, 64, 128):
        n = 256
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x[2 * i + 1] = DC_PROBE
        x[2 * k_imp] = 5.0
        ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 6, 0.0), ("Norm", 28, -30.0)])
        # Block containing sample 64:
        b = 64 // bs
        i0 = b * bs
        if bs >= 2:
            g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
            g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        else:
            # use sample 64+10 and 64+9 (constant u across 64..127!)
            g1 = ref[2 * 74 + 1] / DC_PROBE
            g2 = ref[2 * 73 + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L = inv_curve(20.0 * math.log10(u))
        row.append(f"{L:10.5f}")
    print(f"{k_imp:5d} | " + " ".join(row))
