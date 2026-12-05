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

def run_burst(n_pre, n_on, n_off, amp_on=1.0, amp_off=0.0, bs=64, L_init=-35.0):
    n = n_pre + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        if i < n_pre:
            a = 0.0
        elif i < n_pre + n_on:
            a = amp_on
        else:
            a = amp_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)])
    L_arr = []
    for b in range(n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L_arr.append(inv_curve(20.0 * math.log10(u)))
    return L_arr

# 1. Print EVERY SINGLE 64-sample block during release of 200ms burst -> silence (blks 185..245)
print("=== 1. BLOCK-BY-BLOCK (bs=64) RELEASE OF 200ms BURST -> SILENCE ===")
L_arr = run_burst(0, 9600, 24000, amp_on=1.0, amp_off=0.0, bs=64)
for b in range(149, 235):
    dL = L_arr[b] - L_arr[b-1] if b > 0 else 0.0
    if b <= 153 or b >= 188:
        print(f"  blk {b:3d} (+{b-150:2d}, {(b-150)*64/SR*1000:5.2f}ms): L={L_arr[b]:10.6f}  dL={dL:+10.7f}")

# 2. Check pre-silence effect! 20ms burst with n_pre = 0 vs 19200 (400ms) vs 48000 (1000ms)
print("\n=== 2. BURST DURATION vs PRE-SILENCE TIME ===")
dt = 64.0 / SR
for label, n_pre, n_on in [
    ("pre=0,    on=20ms ", 0,     960),
    ("pre=400,  on=20ms ", 19200, 960),
    ("pre=1000, on=20ms ", 48000, 960),
    ("pre=0,    on=400ms", 0,     19200),
    ("pre=1000, on=400ms", 48000, 19200),
]:
    L_a = run_burst(n_pre, n_on, 96000, amp_on=1.0, amp_off=0.0, bs=64)
    b0 = (n_pre + n_on) // 64
    L_pk = L_a[b0 + 1]
    drops = []
    for t_ms in (100, 200, 500, 1000, 1500):
        k = int(round((t_ms / 1000.0) / dt))
        drops.append(f"@{t_ms}ms:{L_a[b0+k]-L_pk:+.4f}")
    print(f"  {label} (L_pk={L_pk:8.4f}): " + " ".join(drops))

# 3. Check 200ms burst -> silence vs -40dB vs -60dB vs -70dB vs -80dB (find exact silence gate threshold!)
print("\n=== 3. FIND EXACT RELEASE SILENCE GATE THRESHOLD (200ms 0dBFS -> quiet tone) ===")
for db_off in (-20, -30, -40, -50, -55, -60, -65, -70, -75, -80, -100, -200):
    amp_off = 0.0 if db_off <= -150 else 10.0 ** (db_off / 20.0)
    L_a = run_burst(0, 9600, 144000, amp_on=1.0, amp_off=amp_off, bs=64)
    b0 = 9600 // 64
    vals = []
    for t_ms in (500, 1000, 1500, 2000, 2500):
        k = int(round((t_ms / 1000.0) / dt))
        vals.append(f"@{t_ms:4d}ms:{L_a[b0+k]:8.4f}")
    print(f"  off={db_off:4d}dBFS: " + " ".join(vals))
