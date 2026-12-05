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

# 1. UNGATED FALLING: dur_on = 1s, 3s, 6s, 12s, 24s @ 0dB -> 8s @ -15dB
# Measure exact dL/blk4k right after dropping past deadband, AND check if decay saturates at long dur_on!
print("=== 1. UNGATED FALLING (dur_on = 1, 3, 6, 12, 24 s @ 0dB -> 8s @ -15dB) ===")
for dur_on in (1.0, 3.0, 6.0, 12.0, 24.0):
    n_on = int(round(dur_on * SR / 4096)) * 4096
    n_off = 8 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (-15.0 / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b0_4k = n_on // 4096
    vals = []
    for k in (10, 15, 20, 30, 40, 60, 80):
        b = (b0_4k + k) * 8
        if b < len(La):
            dL = La[b] - La[b - 8]
            vals.append(f"+{k:2d}:{La[b]:7.3f}({dL:+.4f})")
    print(f"  dur={dur_on:4.1f}s ({b0_4k:3d}b): " + " ".join(vals))

# 2. PLUNGE vs dur_on = 3, 6, 12, 24 s @ 0dB -> -25 dB!
print("\n=== 2. PLUNGE BLOCK vs dur_on = 3, 6, 12, 24 s @ 0dB -> -25 dB ===")
for dur_on in (3.0, 6.0, 12.0, 24.0):
    n_on = int(round(dur_on * SR / 4096)) * 4096
    n_off = 6 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (-25.0 / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b0_4k = n_on // 4096
    drops = [(k, La[(b0_4k+k)*8] - La[(b0_4k+k-1)*8], La[(b0_4k+k)*8]) for k in range(1, 68) if (b0_4k+k)*8 < len(La)]
    wk, wd, wL = min(drops, key=lambda t: t[1])
    print(f"  dur={dur_on:4.1f}s ({b0_4k:3d}b): plunge @+{wk:2d} (dL={wd:+.4f}, L={wL:8.4f}) | @+40:{La[(b0_4k+40)*8]:8.4f} @+60:{La[(b0_4k+60)*8]:8.4f}")

# 3. SILENCE vs -35 dB vs -55 dB vs -75 dB after 3s @ 0dB (check absolute gate & silence behavior!)
print("\n=== 3. AFTER 3s @ 0dB -> -35, -55, -65, -75 dB, silence (for 10s) ===")
for db_off in (-35.0, -55.0, -65.0, -75.0, -200.0):
    n_on = 3 * SR
    n_off = 10 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 0.0 if db_off < -150 else 10.0 ** (db_off / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b0_4k = n_on // 4096
    vals = [f"+{k:3d}:{La[(b0_4k+k)*8]:7.3f}" for k in (10, 20, 40, 60, 80, 100, 115)]
    print(f"  off={db_off:6.1f} dB: " + " ".join(vals))
