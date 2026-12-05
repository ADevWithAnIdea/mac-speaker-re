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

def run_L(x, bs=512, L_init=-35.0):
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

# 1. Sweep dur_on = 20..120 blocks of 4096 (step 10) @ 0dB -> 30 blocks @ -15dB
# Find exact periodicity / cap of N!
print("=== 1. SWEEP dur_on = 20..140 blk4k @ 0dB -> 40 blk4k @ -15dB ===")
for b_on in range(20, 150, 10):
    n_on = b_on * 4096
    n_off = 40 * 4096
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (-15.0 / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b20 = (b_on + 20) * 8
    b30 = (b_on + 30) * 8
    b39 = (b_on + 39) * 8
    d20 = La[b20] - La[b20 - 8]
    d30 = La[b30] - La[b30 - 8]
    print(f"  b_on={b_on:3d} ({b_on*4096/SR:5.2f}s): @+20={La[b20]:8.4f} (dL={d20:+.5f}) | @+30={La[b30]:8.4f} (dL={d30:+.5f}) | @+39={La[b39]:8.4f}")

# 2. Print EVERY SINGLE blk4k of dur_on=35 blk4k -> 85 blk4k @ -15 dB (see exact jump around +60..+85!)
print("\n=== 2. EVERY blk4k AROUND +50..+85 OF b_on=35 -> -15 dB ===")
n_on = 35 * 4096
n_off = 90 * 4096
n = n_on + n_off
x = array.array("f", [0.0] * (2 * n))
a_off = 10.0 ** (-15.0 / 20.0)
for i in range(n):
    a = 1.0 if i < n_on else a_off
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-35.0)
for k in range(55, 88):
    b = (35 + k) * 8
    dL = La[b] - La[b - 8]
    print(f"  tot={35+k:3d} (+{k:2d}): L={La[b]:10.6f}  dL={dL:+9.6f}")

# 3. Print EVERY SINGLE blk4k of b_on=35 -> -65 dB (see exact steps -1.009 -> -1.661 -> -1.784 -> -1.906!)
print("\n=== 3. EVERY blk4k WHERE L CHANGES FOR b_on=35 -> -65 dB ===")
n_on = 35 * 4096
n_off = 120 * 4096
n = n_on + n_off
x = array.array("f", [0.0] * (2 * n))
a_off = 10.0 ** (-65.0 / 20.0)
for i in range(n):
    a = 1.0 if i < n_on else a_off
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-35.0)
for k in range(1, 120):
    b = (35 + k) * 8
    dL = La[b] - La[b - 8]
    if abs(dL) > 1e-4:
        print(f"  tot={35+k:3d} (+{k:3d}): L={La[b]:10.6f}  dL={dL:+9.6f}")
