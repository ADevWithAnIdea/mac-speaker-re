import array
import ctypes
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

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
powf = libm.powf; powf.argtypes = [ctypes.c_float, ctypes.c_float]; powf.restype = ctypes.c_float
expf = libm.expf; expf.argtypes = [ctypes.c_float]; expf.restype = ctypes.c_float
exp2f = libm.exp2f; exp2f.argtypes = [ctypes.c_float]; exp2f.restype = ctypes.c_float
logf = libm.logf; logf.argtypes = [ctypes.c_float]; logf.restype = ctypes.c_float

def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]

def fhex(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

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

def test_db2lin_ulps():
    print("=== 1. TEST EXACT dB->LINEAR & CURVE ARITHMETIC ===")
    # Note: in our previous check, y[0] = g[0] * DC_PROBE where g[0] = b0*u + z1!
    # Wait: if z1 = g_init * (1 - b0), then g[0] = fmaf(b0, u, z1)!!
    # Check if g0 = fmaf(b0, u, u*(1-b0)) ALREADY loses 1-2 ULPs vs u!!
    n = 16
    x_dc = array.array("f", [DC_PROBE] * (2 * n))
    for L in (-22.0, -21.0, -20.5, -20.0, -19.0, -18.0, -29.0, -12.0, -6.0):
        ref0 = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 6, 0.0), ("Norm", 28, float(L))])
        g0 = ref0[0] / DC_PROBE
        gdb = eval_curve(L)
        u_f64 = f32(10.0 ** (gdb / 20.0))
        u_powf = powf(10.0, f32(gdb / 20.0))
        u_powf_mul = powf(10.0, f32(f32(gdb) * f32(0.05)))
        u_expf = expf(f32(f32(gdb) * f32(math.log(10.0) / 20.0)))
        u_exp2f = exp2f(f32(f32(gdb) * f32(math.log2(10.0) / 20.0)))
        # simulate 1 step of scalar TDF-II with u: z1 = f32(u * f32(1.0 - b0_200)); out = f32(b0_200 * u + z1)
        def step1(u):
            z1 = f32(u * f32(1.0 - b0_200))
            return f32(b0_200 * u + z1)
        print(f"  L={L:6.2f}: ref={fhex(g0)} | s1(f64)={fhex(step1(u_f64))} s1(powf)={fhex(step1(u_powf))} s1(powf*0.05)={fhex(step1(u_powf_mul))} s1(expf)={fhex(step1(u_expf))} s1(exp2f)={fhex(step1(u_exp2f))}")

def probe_bs_all_on_1khz():
    print("\n=== 2. 1 kHz SINE AT @512, @1024, @2048 ACROSS bs = 1, 16, 32, 64, 128, 256, 512 ===")
    n = 2048
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    for bs in (1, 16, 32, 64, 128, 256, 512):
        ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
        vals = []
        for s in (512, 1024, 1536, 2048):
            g1 = ref[2 * (s - 1) + 1] / DC_PROBE
            g2 = ref[2 * (s - 2) + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
            L = inv_curve(20.0 * math.log10(u))
            vals.append(f"@{s}:{L:9.5f}")
        print(f"  bs={bs:3d}: " + "  ".join(vals))

def probe_bs1_exact_transitions():
    print("\n=== 3. BS=1 EXACT TRANSITION SAMPLES ON 12 kHz (samp 0..320) ===")
    n = 320
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    ov = [("Norm", 6, 0.0), ("Norm", 28, -30.0)]
    ref = oracle.run_box("Norm", x, 2, block_size=1, overrides=ov)
    g = [ref[2 * i + 1] / DC_PROBE for i in range(n)]
    # Exact inversion of scalar TDF-II with f32
    g_init = f32(10.0 ** (eval_curve(-30.0) / 20.0))
    z1 = g_init * (1.0 - b0_200)
    us = []
    for i in range(n):
        u = (g[i] - z1) / b0_200
        z1 = b0_200 * u - a1_200 * g[i]
        us.append(u)
    for i in range(n):
        if i == 0 or abs(us[i] - us[i-1]) > 0.005:
            L = inv_curve(20.0 * math.log10(us[i]))
            print(f"  samp={i:3d}: u={us[i]:.8f}  L={L:10.5f}")

def probe_steady_state_offset():
    print("\n=== 4. STEADY-STATE 12 kHz & 1 kHz & 4 kHz & 500 Hz & 200 Hz (0.3s, bs=64, sc_hp=0 and 1) ===")
    # Run 0.3 s = 14400 samples (10 * 30 ms time constants => p_fast within 4.5e-5 of steady state,
    # and BEFORE Branch 2 98-block median = 1.045 s or Branch 3 can take over!)
    n = 14400
    for sc_hp in (0, 1):
        print(f"\n  --- enable_sc_hp = {sc_hp} ---")
        for freq in (100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16000.0):
            x = array.array("f", [0.0] * (2 * n))
            for i in range(n):
                x[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
                x[2 * i + 1] = DC_PROBE
            ov = [("Norm", 6, 0.0), ("Norm", 10, float(sc_hp)), ("Norm", 28, -30.0)]
            ref = oracle.run_box("Norm", x, 2, block_size=64, overrides=ov)
            g1 = ref[2 * (n - 1) + 1] / DC_PROBE
            g2 = ref[2 * (n - 2) + 1] / DC_PROBE
            u = (g1 + a1_200 * g2) / (2.0 * b0_200)
            L_ref = inv_curve(20.0 * math.log10(u))
            # Theoretical BS.1770-4 Stage 1 + Stage 2 magnitude^2
            w = 2.0 * math.pi * freq / SR
            ejw = complex(math.cos(-w), math.sin(-w))
            ej2w = ejw * ejw
            # Stage 1 BS.1770-4 exact
            H1 = (1.53512485958697 + (-2.69169618940638)*ejw + 1.19839281085285*ej2w) / (1.0 + (-1.69065929318241)*ejw + 0.73248077421585*ej2w)
            if sc_hp == 0:
                H2 = (1.0 - 2.0*ejw + 1.0*ej2w) / (1.0 + (-1.99004745483398)*ejw + 0.99007225036621*ej2w)
            else:
                k = math.tan(math.pi * 80.0 / SR)
                nrm = 1.0 / (1.0 + math.sqrt(2.0)*k + k*k)
                H2 = (nrm - 2.0*nrm*ejw + nrm*ej2w) / (1.0 + 2.0*(k*k - 1.0)*nrm*ejw + (1.0 - math.sqrt(2.0)*k + k*k)*nrm*ej2w)
            p_th = 0.5 * (abs(H1 * H2) ** 2)
            L_raw = 10.0 * math.log10(p_th)
            offset = L_ref - L_raw
            print(f"    f={freq:7.1f} Hz: L_ref={L_ref:9.5f}  10log10(p_th)={L_raw:9.5f}  offset(L_ref - 10log10(p))={offset:+10.6f} dB")

if __name__ == "__main__":
    test_db2lin_ulps()
    probe_bs_all_on_1khz()
    probe_bs1_exact_transitions()
    probe_steady_state_offset()
