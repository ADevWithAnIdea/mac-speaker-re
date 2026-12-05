"""Step 88: Pin down EXACTLY (1) rat formula (+1e-6 vs max vs sqrt+1e-12),
(2) why DC=1.5 bs=64 had dD = -0.000018 dB, and (3) what differs in LF512 blk 11 & HF512 blks 187..202!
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
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]; acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

secs_f64 = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs_f64.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
setup = acc.vDSP_biquad_CreateSetup((ctypes.c_double*15)(*secs_f64), 3)

# 1. Test step84 j=0 with +1e-6 vs max(rat, 1e-6) vs sqrt(e_bp/(e_full+1e-12)+1e-12)!
print("=== 1. TEST +1e-6 vs max(..., 1e-6) AT rat = 0.0156 (10031 Hz + 469 Hz) ===")
N_ss = 30720
kf = 107
for A_low, A_hi in [(0.5, 0.0087), (0.05, 0.00087), (1.5, 0.0261)]:
    L_s = [f32(A_low * math.sin(2*math.pi*5*i/512.0) + A_hi * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
    delay = (ctypes.c_float*8)()
    xa = array.array("f", L_s); ya = array.array("f", [0.0]*N_ss)
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_ss)
    r512 = float(libm.expf(ctypes.c_float(f32(-512.0/4800.0))))
    D_plus = D_max = D_pow = 0.0
    for blk in range(N_ss // 512):
        s_i = blk * 512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
        D_plus = r512*D_plus + (1-r512)*(20.0*math.log10(rb/(rf+1e-6) + 1e-6))
        D_max  = r512*D_max  + (1-r512)*max(-120.0, 20.0*math.log10(max(1e-30, rb/(rf+1e-6))))
        D_pow  = r512*D_pow  + (1-r512)*(10.0*math.log10((rb*rb)/(rf*rf+1e-12) + 1e-12))
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    u0 = f2u(f32(pow(10.0, 0.5*(D_plus+30)/20.0)*float(S_safe)))
    best = (99999, u0)
    for ds in range(-1000, 1001):
        sv = u2f(u0+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*1024)
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
        dc = oracle.compare_f32(sub_r, p)["diffs"]
        if dc < best[0]: best = (dc, u0+ds)
        if dc == 0: break
    D_ref = 2.0 * (20.0 * math.log10(u2f(best[1]) / float(S_safe))) - 30.0
    print(f"  A_low={A_low:4.2f} (dc={best[0]}): D_ref={D_ref:+.6f} | err_plus={D_plus-D_ref:+.6f} | err_max={D_max-D_ref:+.6f} | err_pow={D_pow-D_ref:+.6f}")

# 2. Test DC = 0.5, 1.5, 2.5 at bs = 64!
print("\n=== 2. TEST DC = 0.5, 1.5, 2.5 AT bs = 64 (blk 25) ===")
N = 2560
r64 = float(libm.expf(ctypes.c_float(f32(-64.0/4800.0))))
for amp in [0.5, 1.5, 2.5]:
    s_dc = array.array("f", [amp]*(N*2))
    r_dc = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=64, overrides=ov_sat)
    delay = (ctypes.c_float*8)()
    xa = array.array("f", [amp]*N); ya = array.array("f", [0.0]*N)
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N)
    D_plus = D_max = 0.0
    for blk in range(26):
        st = blk * 64
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(st, st+64))/64.0)
        D_plus = r64*D_plus + (1-r64)*(20.0*math.log10(rb/(amp+1e-6)+1e-6))
        D_max  = r64*D_max  + (1-r64)*max(-120.0, 20.0*math.log10(max(1e-30, rb/(amp+1e-6))))
    st = 25 * 64
    y_ref = r_dc[st*2]
    u0 = f2u(f32(pow(10.0, 0.5*(D_plus+30)/20.0)*float(S_safe)))
    best_u = u0
    for ds in range(-128, 129):
        sv = u2f(u0+ds); isv = f32(1.0/sv)
        u = array.array("f", [f32(amp*sv)]); w = array.array("f", [0.0])
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1, 3)
        if f2u(f32(w[0]*isv)) == f2u(y_ref):
            best_u = u0 + ds; break
    D_ref = 2.0 * (20.0 * math.log10(u2f(best_u) / float(S_safe))) - 30.0
    u_plus = f2u(f32(pow(10.0, 0.5*(D_plus+30)/20.0)*float(S_safe)))
    u_max  = f2u(f32(pow(10.0, 0.5*(D_max +30)/20.0)*float(S_safe)))
    print(f"  amp={amp}: D_ref={D_ref:+.7f} | err_u(plus)={u_plus-best_u:+3d} (dD={D_plus-D_ref:+.7f}) | err_u(max)={u_max-best_u:+3d} (dD={D_max-D_ref:+.7f})")
