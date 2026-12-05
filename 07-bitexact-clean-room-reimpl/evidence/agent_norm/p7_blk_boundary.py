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

def measure_L_at_samp(ref, bs, target_samp):
    b = target_samp // bs
    i0 = b * bs
    if bs >= 2:
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
    else:
        g1 = ref[2 * (target_samp + 10) + 1] / DC_PROBE
        g2 = ref[2 * (target_samp + 9) + 1] / DC_PROBE
    u = (g1 + a1_200 * g2) / (2.0 * b0_200)
    return inv_curve(20.0 * math.log10(u))

print("=== CHECK BLOCK BOUNDARY EFFECT FOR blk 0, 1, 2, 3, 4 AT bs=16 AND bs=64 AND bs=128 ===")
for bs in (16, 64, 128):
    print(f"\n--- bs = {bs} ---")
    for blk_end in (bs - 1, 2*bs - 1, 3*bs - 1, 4*bs - 1):
        # Measure at the next multiple of 64 >= blk_end + 1
        t_samp = ((blk_end + 1 + 63) // 64) * 64
        n = t_samp + max(bs, 64) * 2
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x[2 * i + 1] = DC_PROBE
        x[2 * blk_end] = 5.0
        ref_bs = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 6, 0.0), ("Norm", 28, -30.0)])
        ref_1  = oracle.run_box("Norm", x, 2, block_size=1,  overrides=[("Norm", 6, 0.0), ("Norm", 28, -30.0)])
        L_bs = measure_L_at_samp(ref_bs, bs, t_samp)
        L_1  = measure_L_at_samp(ref_1,  1,  t_samp)
        print(f"  k_imp={blk_end:3d} (end of blk {blk_end//bs}) -> meas@{t_samp:3d}: bs={bs:3d} L={L_bs:10.5f} | bs=1 L={L_1:10.5f} | diff={L_bs - L_1:+.6f} dB")
