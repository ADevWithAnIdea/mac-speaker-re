import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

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

def extract_u_exact_per_sample(g_arr, g_init):
    """Exact scalar inversion of 200 Hz 1st-order LPF:
    g[i] = b0 * u[i] + z1[i]
    z1[i+1] = b0 * u[i] - a1 * g[i]
    => u[i] = (g[i] - z1[i]) / b0
    """
    z1 = g_init * (1.0 - b0_200)
    us = []
    for g in g_arr:
        u = (g - z1) / b0_200
        z1 = b0_200 * u - a1_200 * g
        us.append(u)
    return us

def probe_bs1_impulse_and_sine():
    print("=== 1. BS=1 SAMPLE-BY-SAMPLE SIDECHAIN RESPONSE (param 28 = -35, lookahead = 0) ===")
    # Use param 28 = -35 so we're on the active slope (above -39.5) and can see even tiny increases!
    # Wait: at -35, curve slope is small; better: set target=-12, max_gain=20, up_range=20 -> slope = -0.5 all the way to -52!
    # Let's keep default AID37 curve first and set param 28 = -30 (still strong slope!).
    n = 256
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE

    # First check bs=1, 8, 16, 32, 64, 128, 256 on 12 kHz with param 28 = -30
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    g_init = 10.0 ** (eval_curve(-30.0) / 20.0)
    for bs in (1, 16, 32, 64, 128, 256):
        ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
        g = [ref[2 * i + 1] / DC_PROBE for i in range(n)]
        us = extract_u_exact_per_sample(g, g_init)
        # Find where u changes!
        changes = []
        prev = us[0]
        for i in range(n):
            if i == 0 or abs(us[i] - prev) > 1e-5:
                L = inv_curve(20.0 * math.log10(max(us[i], 1e-6)))
                changes.append((i, us[i], L))
                prev = us[i]
        print(f"\n  bs={bs:3d}: {len(changes)} distinct u transitions (showing first 12):")
        for idx, uval, Lval in changes[:12]:
            print(f"    samp={idx:3d}: u={uval:.8f}  L={Lval:10.5f}")

def probe_bs_dependence_on_constant_power():
    print("\n=== 2. 12 kHz STEADY STATE (samp=512..4096) ACROSS bs=16,32,64,128,256,512 ===")
    n = 4096
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    for bs in (16, 32, 64, 128, 256, 512):
        ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
        # Check u at samp = 512, 1024, 2048, 4096 (last block ending at that sample)
        vals = []
        for s in (512, 1024, 2048, 4096):
            g1 = ref[2 * (s - 1) + 1] / DC_PROBE
            g2 = ref[2 * (s - 2) + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
            L = inv_curve(20.0 * math.log10(u))
            vals.append(f"@{s}:{L:8.4f}")
        print(f"  bs={bs:3d}: " + "  ".join(vals))

def probe_bspline_exact_table():
    print("\n=== 3. B-SPLINE EXACT ULP DIAGNOSIS ===")
    n = 512
    x_dc = array.array("f", [DC_PROBE] * (2 * n))
    # Test linear-region points (-21.0, -20.5, -20.0, -19.5, -19.0, -18.5, -18.0)
    # where exact B-spline = exact PWL = -(8/17)*(L + 12)
    for L in (-22.0, -21.5, -21.0, -20.5, -20.0, -19.5, -19.0, -18.5, -18.0, -29.0, -12.0, -6.0):
        ref = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 28, float(L))])
        g_ref = ref[2 * 511] / DC_PROBE
        # With bs=1, check exact f32 u
        # Actually with bs=1, g_ref[0] = b0*u + z1 = g_init! Wait: y[0] = g[0] * DC_PROBE = g_init * DC_PROBE
        # Let's check with lookahead=0 so y[0] is directly g_init * DC_PROBE!
        ref0 = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 6, 0.0), ("Norm", 28, float(L))])
        g0 = ref0[0] / DC_PROBE
        g_end = ref0[2 * 511] / DC_PROBE
        gdb_exact = eval_curve(L)
        g_f64 = struct.unpack("f", struct.pack("f", 10.0 ** (gdb_exact / 20.0)))[0]
        # What about powf(10.0f, (float)gdb / 20.0f)?
        gdb_f32 = struct.unpack("f", struct.pack("f", gdb_exact))[0]
        # Check hex of g0 and g_f64
        h_ref = struct.unpack("<I", struct.pack("<f", g0))[0]
        h_f64 = struct.unpack("<I", struct.pack("<f", g_f64))[0]
        ulp = h_ref - h_f64
        print(f"  L={L:6.2f}: g0={g0:.9f} ({hex(h_ref)}) vs f64={g_f64:.9f} ({hex(h_f64)}) ulp={ulp:+d} | gdb_ref={20*math.log10(g0):.8f} exact={gdb_exact:.8f} diff={20*math.log10(g0)-gdb_exact:+.8f}")

if __name__ == "__main__":
    probe_bs1_impulse_and_sine()
    probe_bs_dependence_on_constant_power()
    probe_bspline_exact_table()
