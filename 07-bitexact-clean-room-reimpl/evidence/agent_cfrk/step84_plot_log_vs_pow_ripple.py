"""Step 84: EXPOSE THE EXACT FAST-LOG / FAST-POW APPROXIMATION IN THE DETECTOR!
1) Sweep rat = rb/(rf+1e-6)+1e-6 across 32 points in ONE octave [2^-6, 2^-5] (D in [-36.12, -30.10] dB)
   and plot exact (D_ref - D_sim) vs m = mantissa(rat) in [1, 2)!
2) Also test pure DC = 1.5 at bs = 64 (so rat = 1e-6 is FIXED, while s_db sweeps across [-5, 0] dB!)
   to separate fast_log10(rat) from fast_pow10(s_db/20) with 100% certainty!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t,
]
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

# =========================================================================
# 1. SEPARATION TEST: PURE DC = 1.5 AT bs = 64 (FIXED rat = 1e-6, SWEEPING s_db!)
# =========================================================================
print("=== 1. PURE DC = 1.5 AT bs = 64 (FIXED rat = 1e-6, SWEEPING s_db in [-5, 0]) ===")
N_dc = 2560 # 40 blocks of 64
s_dc = array.array("f", [1.5]*(N_dc*2))
r_dc = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=64, overrides=ov_sat)

setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
delay = (ctypes.c_float * 8)()
xa = array.array("f", [1.5]*N_dc); ya = array.array("f", [0.0]*N_dc)
acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_dc)
acc.vDSP_biquad_DestroySetup(setup)

D = 0.0; r64 = float(libm.expf(ctypes.c_float(-64.0/4800.0)))
for blk in range(N_dc // 64):
    st = blk * 64
    rf = 1.5
    rb = math.sqrt(sum(ya[i]*ya[i] for i in range(st, st+64))/64.0)
    D = r64*D + (1.0 - r64)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
    if -39.8 < D < -30.2:
        s_db = 0.5*(D + 30.0)
        u0 = f2u(f32(pow(10.0, s_db/20.0)*float(S_safe)))
        y_ref = r_dc[st*2]
        # Find exact sv matching y_ref
        best_u = u0
        for ds in range(-16, 17):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [f32(1.5*sv)]); w = array.array("f", [0.0])
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1, 3)
            if f2u(f32(w[0]*isv)) == f2u(y_ref):
                best_u = u0 + ds; break
        print(f"  DC blk {blk:2d}: D={D:+8.4f}, s_db={s_db:+7.4f}, S_ulp_err={u0 - best_u:+3d}")

# =========================================================================
# 2. SWEEP rat ACROSS ONE FULL OCTAVE m in [1.0, 2.0) (rat = m * 2^-6)!
# =========================================================================
print("\n=== 2. SWEEP rat = m * 2^-6 ACROSS m in [1.0, 2.0) (32 POINTS) ===")
N_ss = 30720
kf = 107 # 10031.25 Hz FIXED
for j in range(32):
    m_tgt = 1.0 + j / 32.0
    rat_tgt = m_tgt * (2.0**-6) # in [0.015625, 0.03125] -> D in [-36.12, -30.10] dB!
    A_f = 0.5 * rat_tgt / 0.898
    L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)

    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_s); ya = array.array("f", [0.0]*N_ss)
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_ss)
    acc.vDSP_biquad_DestroySetup(setup)
    D = 0.0; r512 = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
    rat_last = 0.0
    for blk in range(N_ss // 512):
        s_i = blk * 512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
        rat_last = rb/(rf+1e-6)+1e-6
        D = r512*D + (1-r512)*(20.0*math.log10(rat_last))
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    u0 = f2u(f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe)))
    best = (9999, u0)
    for ds in range(-16, 17):
        sv = u2f(u0+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*1024)
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
        dc = oracle.compare_f32(sub_r, p)["diffs"]
        if dc < best[0]: best = (dc, u0+ds)
    D_ref = 2.0 * (20.0 * math.log10(u2f(best[1]) / float(S_safe))) - 30.0
    m_act = rat_last * (2.0**6)
    print(f"  j={j:2d}: m={m_act:.5f}, rat={rat_last:.6f}, D={D:+8.4f}, S_ulp_err={u0-best[1]:+3d}, D_ref-D_sim={D_ref-D:+.7f} dB")
