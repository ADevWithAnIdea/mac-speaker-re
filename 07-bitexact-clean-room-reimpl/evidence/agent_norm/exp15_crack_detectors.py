import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# === 1. Verify exact Cubic B-spline static gain curve f(L) against oracle for T=-12, M=8, U=9, D=10 ===
def bspline3(u):
    a = abs(u)
    if a < 1.0:
        return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0:
        t = 2.0 - a
        return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U):
        return M
    elif L <= T:
        return -(M / (M + U)) * (L - T)
    else:
        return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    # Knots at L_k = T + k * h
    k0 = math.floor((L - T) / h)
    val = 0.0
    for k in range(k0 - 1, k0 + 3):
        Lk = T + k * h
        val += pwl_gain(Lk, T, M, U, D) * bspline3((L - Lk) / h)
    return val

print("=== 1. Verify uniform cubic B-spline (h=5.5) vs oracle (bs=1 to avoid 8-wide DC offset!) ===")
x256 = array.array("f", [dc]) * (2 * 256)
max_err_db = 0.0
for L in [-40, -36, -34, -32, -30, -29, -28, -26, -24, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0]:
    y = oracle.run_box("Norm", x256, block_size=1, overrides=[("Norm", 28, float(L))])
    g_ora = y[2*144] / dc
    gdb_ora = 20.0 * math.log10(g_ora)
    gdb_pred = eval_bspline_curve(float(L))
    err = gdb_ora - gdb_pred
    if abs(err) > max_err_db: max_err_db = abs(err)
    print(f"  L={L:3d}: ora={gdb_ora:+10.6f} pred={gdb_pred:+10.6f} err={err:+.7f}")
print(f"  MAX ERR = {max_err_db:.7f} dB")

# Build exact inverse of eval_bspline_curve via binary search (accurate to 1e-12 dB!)
def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# === 2. Check L > -4 drift: is it in f(L) (e.g. knot at L=0!) or in detector? ===
print("\n=== 2. Check L=-6..+2 on static curve (param 28) AND with T=-24 ===")
# Remember knots are T + k*5.5: for T=-12, k=2 is -1.0, k=3 is +4.5!
# If pwl_gain clamps or changes slope at L=0 (knot k=2 is -1.0, k=3 is +4.5!), check L=-4..-0.5!
for L in [-5.0, -4.5, -4.0, -3.5, -3.0, -2.0, -1.0, 0.0]:
    y = oracle.run_box("Norm", x256, block_size=1, overrides=[("Norm", 28, L)])
    gdb = 20.0 * math.log10(y[2*144] / dc)
    pred = eval_bspline_curve(L)
    print(f"  param28 L={L:+5.1f}: ora={gdb:+10.6f} pred={pred:+10.6f} diff={gdb-pred:+.7f}")

# === 3. Ripple-free 12 kHz sine (4 samples/cycle) on Detector 1 (attack & release, bs=64)! ===
print("\n=== 3. Detector 1 (bs=64, 12 kHz sine, L-only, amp=0.5, 100 ms pulse then silence) ===")
# Wait: at 12 kHz, K-weighting is +3.35 dB! So amp=0.5 (-6 dBFS) gives L_comp ~ -7 dBFS (nice linear region!)
# Let's use amp=0.5 for 4800 samples (75 blocks of 64 = 100 ms), then silence for 120000 samples (2.5 s)
n_tot = 64 * 2000 # 128000 samples = 2.667 s
x = array.array("f", [0.0]) * (2 * n_tot)
for i in range(4800):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 12000.0 * i / SR)
for i in range(n_tot):
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=64)
k_tan = math.tan(math.pi * 200.0 / SR)
b0 = k_tan / (1.0 + k_tan)
a1 = (k_tan - 1.0) / (1.0 + k_tan)
g_raw = [y[2*i+1] / dc for i in range(n_tot)]
L_blks = []
for blk in range(n_tot // 64):
    if blk < 3:
        L_blks.append(-18.0)
        continue
    n = blk * 64 + 50
    u = (g_raw[n] + a1 * g_raw[n-1]) / (2.0 * b0)
    L_blks.append(inv_bspline(20.0 * math.log10(u)))

print("  Attack (blk=3..35):")
# Find exact plateau at blk=74
L_plat_guess = max(L_blks)
for blk in range(3, 35):
    dL = L_blks[blk] - L_blks[blk-1]
    P = 10.0 ** (L_blks[blk] / 10.0)
    print(f"    blk={blk:3d} (end={(blk+1)*64:5d}): L={L_blks[blk]:+9.5f} dL={dL:+.5f} P={P:.7f}")
print("  Peak & Release start (blk=70..120, then every 40 blocks):")
for blk in list(range(72, 110, 2)) + list(range(120, 1800, 80)):
    dL = L_blks[blk] - L_blks[blk-1]
    print(f"    blk={blk:4d} (end={(blk+1)*64:6d}, {(blk+1)*64/SR*1000:7.2f}ms): L={L_blks[blk]:+9.5f} dL={dL:+.6f}")

# === 4. Gate threshold test: is it ABSOLUTE or RELATIVE? ===
print("\n=== 4. Gate threshold: 4s @ -12 dBFS then 4s @ X dBFS (bs=512) ===")
n_8s = 512 * 750
a1 = 10.0 ** (-12.0 / 20.0)
for x_db in [-30, -34, -36, -38, -40, -44, -48]:
    a2 = 10.0 ** (x_db / 20.0)
    x2 = array.array("f", [0.0]) * (2 * n_8s)
    for i in range(n_8s):
        a = a1 if i < 375 * 512 else a2
        x2[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x2[2*i+1] = dc
    y2 = oracle.run_box("Norm", x2, block_size=512)
    L_mid = inv_bspline(20.0 * math.log10(y2[2*(374*512+511)+1] / dc))
    L_end = inv_bspline(20.0 * math.log10(y2[2*(749*512+511)+1] / dc))
    print(f"  -12 -> {x_db:+3d} dBFS: L@4s={L_mid:+8.4f} -> L@8s={L_end:+8.4f} (dL={L_end - L_mid:+8.4f})")
