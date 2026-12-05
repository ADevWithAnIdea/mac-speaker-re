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

def run_burst(n_on, n_off, amp_on=1.0, amp_off=0.0, bs=64, L_init=-35.0):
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

dt = 64.0 / SR

print("=== 1. DOES RELEASE RATE DEPEND ON L_init (param 28)? (200ms 0dBFS burst -> silence) ===")
for L_init in (-40.0, -35.0, -25.0, -18.0, -12.0):
    L_a = run_burst(9600, 96000, amp_on=1.0, amp_off=0.0, bs=64, L_init=L_init)
    b0 = 9600 // 64
    L_pk = L_a[b0]
    drops = [f"@{t}ms:{L_a[b0+int(round(t/1000/dt))]-L_pk:+.4f}" for t in (200, 500, 1000, 1500)]
    print(f"  L_init={L_init:5.1f} (L_pk={L_pk:8.4f}): " + " ".join(drops))

print("\n=== 2. DOES RELEASE RATE DEPEND ON BURST AMPLITUDE? (200ms burst at 0, -6, -12, -18 dBFS -> silence) ===")
for db_on in (0.0, -6.0, -12.0, -18.0):
    L_a = run_burst(9600, 96000, amp_on=10.0**(db_on/20.0), amp_off=0.0, bs=64, L_init=-35.0)
    b0 = 9600 // 64
    L_pk = L_a[b0]
    drops = [f"@{t}ms:{L_a[b0+int(round(t/1000/dt))]-L_pk:+.4f}" for t in (200, 500, 1000, 1500)]
    print(f"  db_on={db_on:5.1f} (L_pk={L_pk:8.4f}): " + " ".join(drops))

print("\n=== 3. BURST DURATION SWEEP (20ms .. 2000ms -> silence) ===")
for dur_ms in (20, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1500):
    n_on = int(round(dur_ms * 48 / 64)) * 64
    L_a = run_burst(n_on, 96000, amp_on=1.0, amp_off=0.0, bs=64, L_init=-35.0)
    b0 = n_on // 64
    L_pk = L_a[b0]
    # Steady release slope between 1000ms and 1500ms!
    k10 = b0 + int(round(1.0 / dt))
    k15 = b0 + int(round(1.5 / dt))
    slope = (L_a[k15] - L_a[k10]) / 0.5
    drops = [f"@{t}ms:{L_a[b0+int(round(t/1000/dt))]-L_pk:+.4f}" for t in (200, 500, 1000, 1500)]
    print(f"  dur={dur_ms:4d}ms (L_pk={L_pk:8.4f}): " + " ".join(drops) + f" | slope_1-1.5s={slope:+7.3f} dB/s")

print("\n=== 4. FINE SILENCE GATE THRESHOLD (-60 to -65 dBFS in 0.5 dB steps) ===")
for idx in range(120, 131):
    db_off = -idx * 0.5
    L_a = run_burst(9600, 120000, amp_on=1.0, amp_off=10.0**(db_off/20.0), bs=64, L_init=-35.0)
    b0 = 9600 // 64
    L_1500 = L_a[b0 + int(round(1.5 / dt))]
    L_2000 = L_a[b0 + int(round(2.0 / dt))]
    L_f_ss = -6.969 + db_off
    L_bs1770 = 1.032 + db_off - 0.691
    print(f"  off={db_off:6.1f} dBFS (L_f={L_f_ss:6.2f}, L_1770={L_bs1770:6.2f}): @1500ms={L_1500:8.4f}  @2000ms={L_2000:8.4f}")
