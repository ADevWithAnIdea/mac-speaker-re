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

# 1. Measure exact tau(t_active) at T_warm = 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 10, 15 s!
# Warm up at -30 dBFS, then 0.2s 0 dBFS, then drop to silence; measure tau at +60b (80 ms, where L_fast = -11.55)
print("=== 1. EXACT tau(T_warm) FROM T_warm = 0..15 s (measured at +60b = 80ms after 0.2s burst -> silence) ===")
# Precompute exact L_fast(t) for 12 kHz 0 dBFS 0.2s -> silence
p_ss = 0.5 * (10.0 ** (1.0308 / 10.0))  # 12 kHz steady power
for T_warm in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600
    n_off = 12800  # 200 blocks = 266 ms
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_w = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        if i < n_w: a = a_w
        elif i < n_w + n_on: a = 1.0
        else: a = 0.0
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0)
    b0 = (n_w + n_on) // 64
    # At k = 60 (+80ms), L_fast = -6.9746 + 7.0 - 144.7648 * 0.080 = -11.556
    # Wait: compute exact L_fast at k=50, 60, 80!
    k = 60
    L_fast_k = (La[b0] + 7.0) - 144.764827 * (k * dt)
    L_cur = La[b0 + k]
    dL_dt = (La[b0 + k] - La[b0 + k - 1]) / dt
    tau_est = (L_cur - L_fast_k) / (-dL_dt) if dL_dt < -1e-6 else float("inf")
    # Also check k = 80 (+106.7 ms)
    k2 = 80
    L_fast_k2 = (La[b0] + 7.0) - 144.764827 * (k2 * dt)
    dL_dt2 = (La[b0 + k2] - La[b0 + k2 - 1]) / dt
    tau_est2 = (La[b0 + k2] - L_fast_k2) / (-dL_dt2) if dL_dt2 < -1e-6 else float("inf")
    print(f"  T_warm={T_warm:4.1f}s: L[+60]={L_cur:9.5f} dL/dt={dL_dt:+8.3f} tau60={tau_est:9.5f}s | tau80={tau_est2:9.5f}s")

# 2. Verify param 44 shifts the "hold" time EXACTLY as (7.0 - p44) / 144.765 s!
print("\n=== 2. VERIFY PARAM 44 SHIFTS APPARENT HOLD EXACTLY AS (7.0 - p44)/144.765 s ===")
n_w = 8 * SR; n_on = 9600; n_off = 9600
n = n_w + n_on + n_off
x = array.array("f", [0.0] * (2 * n))
a_w = 10.0 ** (-30.0 / 20.0)
for i in range(n):
    a = a_w if i < n_w else (1.0 if i < n_w + n_on else 0.0)
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
b0 = (n_w + n_on) // 64
for p44 in (-2.0, 0.0, 2.0):
    La = run_L(x, bs=64, L_init=-35.0, extra_ov=[("Norm", 44, p44)])
    L_pk = La[b0]
    first_drop = next((b - b0 for b in range(b0 + 2, b0 + 100) if La[b] < L_pk - 0.001), -1)
    pred_ms = (7.0 - p44) / 144.764827 * 1000.0
    print(f"  p44={p44:+4.1f}: L_pk={L_pk:8.4f}, first_drop=+{first_drop:2d}b ({first_drop*dt*1000:5.2f}ms) | predicted (7-p44)/144.76={pred_ms:5.2f}ms")

# 3. Exact Branch 2 (512-sample blocks 45..80) on continuous 0 dBFS 12 kHz tone!
print("\n=== 3. EXACT BRANCH 2 (512-sample blocks 45..85) ON CONTINUOUS 0 dBFS 12 kHz ===")
n = 2 * SR
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La512 = run_L(x, bs=512, L_init=-35.0)
L_b2_ss = -3.96920
for b in range(47, 82):
    # Convert L back to linear ratio relative to Branch 2 steady state (-3.96920)
    lin_ratio = 10.0 ** ((La512[b] - L_b2_ss) / 10.0)
    print(f"  blk512={b:2d} (t={b*512/SR*1000:6.2f}ms): L={La512[b]:10.6f}  10^((L-Lss)/10)={lin_ratio:.6f}")

# 4. Exact Branch 3 (4096-sample blocks 0..40) on continuous 0 dBFS 12 kHz (L_init = -35 vs -18 vs -12)!
print("\n=== 4. EXACT BRANCH 3 (4096-sample blocks 8..28) ON 0 dBFS 12 kHz (L_init=-35 vs -18) ===")
n = 4 * SR
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
for Li in (-35.0, -18.0):
    La512 = run_L(x, bs=512, L_init=Li)
    print(f"\n  --- L_init = {Li} ---")
    for b4k in range(8, 30):
        # 1 block of 4096 = 8 blocks of 512
        b512 = b4k * 8
        if b512 >= len(La512): break
        L_val = La512[b512]
        # Ratio in power relative to steady state -0.96921
        p_ratio = 10.0 ** ((L_val - (-0.96921)) / 10.0)
        print(f"    blk4096={b4k:2d} (b512={b512:3d}, t={b4k*4096/SR*1000:7.2f}ms): L={L_val:10.6f}  p/p_ss={p_ratio:.6f}")
