import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC_PROBE = 1.0 / 65536.0

# 200 Hz 1st-order bilinear Butterworth LPF (exact f32 coeffs)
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
    # Curve is strictly decreasing for L > -39.5; invert by bisection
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

def invert_u_from_block(g_prev, g_blk):
    """Exact inversion of 1st-order LPF g[k] = b0*u + z1, z1 = b0*u - a1*g[k]
    Wait: for constant input u over block, g[k] = u + (-a1)^k * (g_prev - u) in exact math,
    or even simpler: from g[0] and g[1] (scalar recurrence: g[k+1] + a1*g[k] = b0*(u[k+1]+u[k]) = 2*b0*u)
    """
    # Use the last two samples of the block where u is constant!
    # Wait: g[n-1] + a1*g[n-2] = 2*b0*u  =>  u = (g[n-1] + a1*g[n-2]) / (2*b0)
    return (g_blk[-1] + a1_200 * g_blk[-2]) / (2.0 * b0_200)

def check_bspline():
    print("=== A. FINE STATIC B-SPLINE PROBE (-36 to -6, step 0.5 dB) ===")
    n = 512
    x_dc = array.array("f", [DC_PROBE] * (2 * n))
    diffs = []
    for idx in range(-72, -11):
        L = idx * 0.5
        ref = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
        g_ref = ref[2 * 511] / DC_PROBE
        gdb_ref = 20.0 * math.log10(g_ref)
        gdb_mod = eval_curve(L)
        g_mod = struct.unpack("f", struct.pack("f", 10.0 ** (gdb_mod / 20.0)))[0]
        # compare bit patterns of g_ref vs g_mod
        # Wait: g_ref went through 200 Hz LPF with constant input! Check exact model output
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
        res = oracle.compare_f32(ref, pred)
        err_db = gdb_ref - gdb_mod
        if res["max_ulp"] > 1 or abs(L - round(L)) < 1e-9:
            print(f"  L={L:6.2f}: gdb_ref={gdb_ref:11.7f} mod={gdb_mod:11.7f} err={err_db:+.7f} dB  max_ulp={res['max_ulp']}")
        diffs.append((L, err_db, res["max_ulp"]))

def probe_b1_blocks(freq=1000.0, amp=1.0, bs=64, sc_hp=1, n_blocks=40):
    print(f"\n=== B. BRANCH 1 BLOCK-BY-BLOCK: freq={freq} Hz, amp={amp}, bs={bs}, sc_hp={sc_hp} ===")
    n = bs * n_blocks
    # Put sine on L, DC_PROBE on R so we can read g[i] = y_R[i] / DC_PROBE cleanly at EVERY sample!
    # Wait: R=DC_PROBE has power 2.3e-10 (negligible vs amp^2/2 for amp>=0.05)
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = amp * math.sin(2.0 * math.pi * freq * i / SR)
        x[2 * i + 1] = DC_PROBE

    # Set param 6 (lookahead) = 0 so y_R[i] = g[i] * DC_PROBE from sample 0!
    # Wait: let's check if lookahead=0 changes anything in sidechain or only audio delay
    ov = [("Norm", 6, 0.0), ("Norm", 10, float(sc_hp))]
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
    mod = Stage01Norm.from_introspect("Norm", lookahead_ms=0.0, enable_sc_hp=sc_hp).process_interleaved(x, 2, bs)

    res = oracle.compare_f32(ref, mod)
    print("  Overall:", oracle.fmt_cmp("mod vs ref", res))

    print(f"  {'blk':>3s} {'samp':>5s} | {'u_ref':>11s} {'u_mod':>11s} | {'L_ref':>10s} {'L_mod':>10s} {'dL(dB)':>10s}")
    for b in range(min(n_blocks, 32)):
        i0 = b * bs
        g_ref = [ref[2 * (i0 + k) + 1] / DC_PROBE for k in range(bs)]
        g_mod = [mod[2 * (i0 + k) + 1] / DC_PROBE for k in range(bs)]
        u_ref = invert_u_from_block(None, g_ref)
        u_mod = invert_u_from_block(None, g_mod)
        L_ref = inv_curve(20.0 * math.log10(u_ref))
        L_mod = inv_curve(20.0 * math.log10(u_mod))
        print(f"  {b:3d} {i0+bs:5d} | {u_ref:11.8f} {u_mod:11.8f} | {L_ref:10.5f} {L_mod:10.5f} {L_ref - L_mod:+10.6f}")

if __name__ == "__main__":
    check_bspline()
    probe_b1_blocks(freq=1000.0, amp=1.0, bs=64, sc_hp=1, n_blocks=32)
    probe_b1_blocks(freq=1000.0, amp=1.0, bs=64, sc_hp=0, n_blocks=32)
    probe_b1_blocks(freq=1000.0, amp=1.0, bs=512, sc_hp=1, n_blocks=16)
    probe_b1_blocks(freq=12000.0, amp=1.0, bs=64, sc_hp=1, n_blocks=24)
    probe_b1_blocks(freq=200.0, amp=1.0, bs=64, sc_hp=1, n_blocks=24)
