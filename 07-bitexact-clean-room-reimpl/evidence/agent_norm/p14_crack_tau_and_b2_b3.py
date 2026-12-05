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

def run_L(x, bs=64, L_init=-35.0, extra_ov=None):
    ov = [("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)]
    if extra_ov:
        ov.extend(extra_ov)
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

dt = 64.0 / SR

# 1. Warmed-up Branch 1 release!
# Warm up with T_warm seconds of -30 dBFS 12kHz tone (L_f = -37, L_b3 = -31),
# then 0.20s burst at 0 dBFS (L_pk = -6.97), then drop to -30 dBFS (or silence) for 2.0s!
print("=== 1. WARMED-UP BRANCH 1 RELEASE (T_warm of -30 dBFS -> 0.2s 0 dBFS -> drop to -30 dBFS) ===")
for T_warm in (0.0, 1.0, 2.0, 3.0, 5.0, 8.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600  # 0.2 s
    n_off = 96000 # 2.0 s
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_q = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        a = 1.0 if (n_w <= i < n_w + n_on) else a_q
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0)
    b0 = (n_w + n_on) // 64
    L_pk = La[b0]
    # Find hold end (drop > 0.002 dB)
    hold_end = next((b for b in range(b0 + 1, b0 + 200) if La[b] < L_pk - 0.002), -1)
    vals = []
    for ms in (50, 100, 150, 200, 300, 500, 800, 1200):
        k = b0 + int(round(ms / 1000.0 / dt))
        dL = (La[k] - La[k - 1]) / dt
        vals.append(f"@{ms}ms:{La[k]:7.3f}({dL:+6.1f})")
    print(f"  T_warm={T_warm:3.1f}s (hold={hold_end-b0:2d}b={(hold_end-b0)*dt*1000:5.1f}ms): " + " ".join(vals))

# 2. Check warmed-up release (T_warm = 5.0 s) dropping to -30 dBFS vs -40 dBFS vs silence, block-by-block!
print("\n=== 2. WARMED-UP (T_warm=5.0s) DETAILED RELEASE: drop to -30dB vs -40dB vs silence ===")
n_w = 5 * SR
n_on = 9600
n_off = 48000
for name, db_off in [("-30dB", -30.0), ("-40dB", -40.0), ("silence", -200.0)]:
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_w = 10.0 ** (-30.0 / 20.0)
    a_off = 0.0 if db_off < -150 else 10.0 ** (db_off / 20.0)
    for i in range(n):
        if i < n_w: a = a_w
        elif i < n_w + n_on: a = 1.0
        else: a = a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0)
    b0 = (n_w + n_on) // 64
    print(f"\n  --- Warmed-up -> {name} (L_pk={La[b0]:.5f}) ---")
    for k in (0, 1, 10, 20, 35, 37, 38, 39, 40, 42, 45, 50, 60, 80, 100, 150, 200, 300, 400, 600):
        b = b0 + k
        dL = (La[b] - La[b-1]) / dt
        print(f"    +{k:3d}b ({k*dt*1000:6.2f}ms): L={La[b]:9.5f}  dL/dt={dL:+8.3f} dB/s")

# 3. Check param 44 (peak level offset) and param 14 (transient response) on stock AID37!
print("\n=== 3. CHECK PARAM 44 (peak level offset) ON BRANCH 1 ===")
n = 4096
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
for p44 in (-2.0, 0.0, 2.0):
    La = run_L(x, bs=64, L_init=-35.0, extra_ov=[("Norm", 44, p44)])
    print(f"  param44={p44:+4.1f}: L_end={La[-1]:10.6f}")
