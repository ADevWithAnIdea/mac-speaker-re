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
    if a < 1.0:
        return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0:
        t = 2.0 - a
        return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    knee_lo = T - (M + U)
    if L <= knee_lo:
        return M
    elif L <= T:
        return -(M / (M + U)) * (L - T)
    else:
        return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    val = 0.0
    for k in range(k0 - 1, k0 + 3):
        Lk = T + k * h
        val += pwl_gain(Lk, T, M, U, D) * bspline3((L - Lk) / h)
    return val

def inv_curve(gdb, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    lo, hi = -45.0, 20.0
    if gdb >= M - 1e-12:
        return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid, h, T, M, U, D) > gdb:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def probe_bs1_on_1khz_and_impulse():
    print("=== 1. BS=1 ON 1 kHz (samp 0..520, lookahead=0, param 28 = -30) ===")
    n = 520
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    ref = oracle.run_box("Norm", x, 2, block_size=1, overrides=ov)
    g = [ref[2 * i + 1] / DC_PROBE for i in range(n)]
    g_init = struct.unpack("f", struct.pack("f", 10.0 ** (eval_curve(-30.0) / 20.0)))[0]
    z1 = g_init * (1.0 - b0_200)
    us = []
    for i in range(n):
        u = (g[i] - z1) / b0_200
        z1 = b0_200 * u - a1_200 * g[i]
        us.append(u)
    for i in range(n):
        if i == 0 or abs(us[i] - us[i-1]) > 0.0005:
            L = inv_curve(20.0 * math.log10(us[i]))
            print(f"  samp={i:3d}: u={us[i]:.8f}  L={L:10.5f}")

def probe_bs_sweep_1khz_exact():
    print("\n=== 2. BS SWEEP ON 1 kHz: check u at EVERY block ending at 512, 1024 ===")
    n = 1024
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    for bs in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512):
        # ensure n is multiple of bs
        nn = ((1024 + bs - 1) // bs) * bs
        xx = array.array("f", [0.0] * (2 * nn))
        for i in range(nn):
            xx[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
            xx[2 * i + 1] = DC_PROBE
        ref = oracle.run_box("Norm", xx, 2, block_size=bs, overrides=ov)
        # Check u at the last block <= 512 and at first block >= 512
        # Wait: let's print u at sample 511 (index 511) using exact inversion from sample 0!
        g = [ref[2 * i + 1] / DC_PROBE for i in range(nn)]
        g_init = struct.unpack("f", struct.pack("f", 10.0 ** (eval_curve(-30.0) / 20.0)))[0]
        z1 = g_init * (1.0 - b0_200)
        us = []
        for i in range(nn):
            u = (g[i] - z1) / b0_200
            z1 = b0_200 * u - a1_200 * g[i]
            us.append(u)
        # Print u at 64, 128, 256, 511, 512 (if < nn)
        def L_at(idx):
            return inv_curve(20.0 * math.log10(us[idx]))
        s511 = L_at(511)
        s512 = L_at(512) if 512 < nn else float("nan")
        s64 = L_at(64)
        s128 = L_at(128)
        s256 = L_at(256)
        print(f"  bs={bs:3d}: @64={s64:9.5f}  @128={s128:9.5f}  @256={s256:9.5f}  @511={s511:9.5f}  @512={s512:9.5f}")

def probe_impulse_timing():
    print("\n=== 3. SINGLE IMPULSE AT x[k] = 5.0 (check which sample triggers jump at bs=1 and bs=64!) ===")
    # Put a large impulse at k=0, k=10, k=63, k=64 and watch bs=1 and bs=64!
    for k_imp in (0, 1, 31, 62, 63, 64):
        n = 256
        x = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x[2 * i + 1] = DC_PROBE
        x[2 * k_imp] = 5.0
        ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
        ref1 = oracle.run_box("Norm", x, 2, block_size=1, overrides=ov)
        g = [ref1[2 * i + 1] / DC_PROBE for i in range(n)]
        g_init = struct.unpack("f", struct.pack("f", 10.0 ** (eval_curve(-30.0) / 20.0)))[0]
        z1 = g_init * (1.0 - b0_200)
        us = []
        for i in range(n):
            u = (g[i] - z1) / b0_200
            z1 = b0_200 * u - a1_200 * g[i]
            us.append(u)
        first_chg = next((i for i in range(n) if abs(us[i] - us[0]) > 0.001), -1)
        L_chg = inv_curve(20.0 * math.log10(us[first_chg])) if first_chg >= 0 else -30.0
        L_next = inv_curve(20.0 * math.log10(us[first_chg + 64])) if 0 <= first_chg + 64 < n else -30.0
        print(f"  k_imp={k_imp:2d} (bs=1): first_chg @ samp={first_chg:3d} L={L_chg:9.5f} | +64samp L={L_next:9.5f}")

if __name__ == "__main__":
    probe_bs1_on_1khz_and_impulse()
    probe_bs_sweep_1khz_exact()
    probe_impulse_timing()
