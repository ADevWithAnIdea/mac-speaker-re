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

def run_L(x, bs=512, L_init=-18.0):
    ov = [("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)]
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
    n = len(x) // 2
    L_arr = []
    for b in range(n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L_arr.append(inv_curve(20.0 * math.log10(u)))
    return L_arr

# 1. Pure Branch 3 impulse response!
# Start at Li = -18.0, feed -14 dBFS for 10 blk4k? No, feed -14 dBFS for k_pls = 1, 2, 3, 4, 5, 8, 12 blk4k, then silence!
# Remember at -14 dBFS 12 kHz: Branch 1 = -20.97 (< -18!), Branch 2 = -17.97 (only after 49 blks of 512 = 6 blk4k!)
# Wait: use -15 dBFS (Branch 1 = -21.97, Branch 2 = -18.97 -> BOTH strictly < -18.0!! Branch 3 target = -15.97 > -18.0!!)
print("=== 1. PURE BRANCH 3 PULSE TEST (-15 dBFS pulse of len 1..15 blk4k, Li=-18.0 -> Branch 1 & 2 NEVER trigger!) ===")
for n_pls in (1, 2, 4, 6, 8, 10, 12, 16):
    n = 30 * 4096
    x = array.array("f", [0.0] * (2 * n))
    amp = 10.0 ** (-15.0 / 20.0)
    for i in range(n_pls * 4096):
        x[2 * i] = amp * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    for i in range(n):
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-18.0)
    # Find first block where L > -17.999 and final L!
    first_b = next((k for k in range(30) if La[k * 8] > -17.999), -1)
    vals = [f"b{k}:{La[k*8]:.4f}" for k in range(max(0, first_b), min(30, first_b + 6))] if first_b >= 0 else []
    print(f"  n_pls={n_pls:2d} blk4k: first> -18 @b{first_b:2d}, L_end={La[29*8]:9.5f} | " + " ".join(vals))

# 2. Pure Branch 3 step-down from -15 dBFS (3s) -> -18 dBFS (3s) -> check exact onset block of drop!
print("\n=== 2. PURE BRANCH 3 STEP-UP DELAY: 2s @ -15 dBFS -> step to -12 dBFS (Branch 1=-19, Branch 2=-16) ===")
n1 = 24 * 4096
n2 = 24 * 4096
n = n1 + n2
x = array.array("f", [0.0] * (2 * n))
a1 = 10.0 ** (-15.0 / 20.0)
a2 = 10.0 ** (-12.0 / 20.0)
for i in range(n):
    a = a1 if i < n1 else a2
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-18.0)
for k in range(22, 42):
    L = La[k * 8]
    dL = L - La[(k - 1) * 8]
    print(f"  k4k={k:2d} (rel={k-24:+2d}): L={L:10.6f}  dL={dL:+9.6f}")
