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

def run_release(amp_on, n_on, amp_off, n_off, bs=64, L_init=-35.0):
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        a = amp_on if i < n_on else amp_off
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

# 1. Long 5-second release across 4 drop targets: silence, -40 dB, -20 dB, -10 dB
# Use bs=64, n_on = 9600 (0.2s = 150 blks), n_off = 240000 (5.0s = 3750 blks)
n_on = 9600
n_off = 240000
dt = 64.0 / SR
print("=== 1. LONG 5-SECOND BRANCH 1 RELEASE (12 kHz 0.2s burst -> drop) ===")
for name, amp_off in [("silence", 0.0), ("-40dB", 0.01), ("-20dB", 0.1), ("-10dB", 10**(-0.5))]:
    L_arr = run_release(1.0, n_on, amp_off, n_off, bs=64, L_init=-35.0)
    b0 = n_on // 64  # blk 150
    L_pk = L_arr[b0]
    print(f"\n--- {name} (L_peak={L_pk:.5f}) ---")
    # Check exact hold blocks 150..200
    hold_end = next((b for b in range(b0 + 1, b0 + 100) if L_arr[b] < L_arr[b0 + 1] - 1e-5), -1)
    print(f"  L[150]={L_arr[b0]:.6f}, L[151]={L_arr[b0+1]:.6f}, first drop after 151 at blk={hold_end} (+{hold_end - b0} blks = {(hold_end - b0)*dt*1000:.2f} ms)")
    # Print at key times from 0.05s to 5.0s
    for t_ms in (50, 60, 80, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 2500, 3000, 4000, 4950):
        k = int(round((t_ms / 1000.0) / dt))
        b = b0 + k
        if b >= len(L_arr) - 1: break
        dL = L_arr[b] - L_arr[b - 1]
        d2L = (L_arr[b + 1] - L_arr[b]) - dL
        print(f"  t={t_ms:4d}ms (b={b:4d}): L={L_arr[b]:9.5f}  dL/dt={dL/dt:+8.3f} dB/s  d2L/dt2={d2L/(dt*dt):+8.2f} dB/s^2")

# 2. Check if hold/release depends on burst duration (0.02s vs 0.20s vs 0.50s)!
print("\n=== 2. DOES RELEASE DEPEND ON BURST DURATION (0.02s vs 0.20s vs 0.50s)? ===")
for dur_ms in (20, 100, 200, 400):
    n_on_d = int(round(dur_ms * 48 / 64)) * 64
    L_arr = run_release(1.0, n_on_d, 0.0, 96000, bs=64, L_init=-35.0)
    b0 = n_on_d // 64
    L_pk = L_arr[b0 + 1]
    hold_end = next((b for b in range(b0 + 2, b0 + 100) if L_arr[b] < L_pk - 1e-5), -1)
    # Check drop from L_pk at +200ms, +500ms, +1000ms, +1500ms
    drops = []
    for t_ms in (200, 500, 1000, 1500):
        k = int(round((t_ms / 1000.0) / dt))
        drops.append(f"@{t_ms}ms:{L_arr[b0+k]-L_pk:+.4f}")
    print(f"  dur={dur_ms:3d}ms (L_pk={L_pk:8.4f}): hold={hold_end-b0:2d}blks ({(hold_end-b0)*dt*1000:5.1f}ms) | " + " ".join(drops))
