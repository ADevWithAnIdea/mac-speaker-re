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

# 1. Play 4.0s @ -14 dBFS (hits -14.9692 at blk 30), then step by d_db in (+0.2, +0.5, +1.0, -0.2, -0.5, -1.0, -1.5, -2.0) for 3.0s!
print("=== 1. AFTER 4s @ -14 dBFS (L=-14.9692), STEP BY d_db FOR 4s ===")
n1 = 48 * 4096
n2 = 48 * 4096
n = n1 + n2
for d_db in (+0.2, +0.5, +1.0, +2.0, -0.2, -0.5, -1.0, -1.5, -2.0):
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-14.0 / 20.0)
    a2 = 10.0 ** ((-14.0 + d_db) / 20.0)
    for i in range(n):
        a = a1 if i < n1 else a2
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-18.0)
    vals = [f"+{k:2d}:{La[(48+k)*8]:8.4f}" for k in (0, 2, 5, 10, 15, 25, 45)]
    print(f"  step {d_db:+4.1f} dB: " + " ".join(vals))

# 2. Check tone=0, Li=-18 all the way from blk 15 to blk 80 (does it ALSO hit a brick wall at -0.9692?!)
print("\n=== 2. tone=0, Li=-18 FROM blk 25..75 (watch brick wall!) ===")
n = 80 * 4096
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-18.0)
for k in range(25, 75, 2):
    L = La[k * 8]
    dL = L - La[(k - 1) * 8]
    print(f"  blk4k={k:2d}: L={L:10.6f}  dL={dL:+9.6f}")
