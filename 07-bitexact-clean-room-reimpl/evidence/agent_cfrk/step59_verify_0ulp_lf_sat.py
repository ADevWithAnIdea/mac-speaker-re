"""Step 59: EUREKA VERIFICATION!
Test `d_blk = 20 * log10(rms_bp / (rms_full + 1e-6) + 1e-6)` + `vDSP_vpoly`
on system_sounds LF blocks 0..15 (exact float32 vs float64 variants) -> TARGET: 0/1,226,268 (0 ULP)!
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
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t,
]
acc.vDSP_svesq.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]; libm.sqrtf.restype = ctypes.c_float

S_refs = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
D_refs = {8: -30.2347356, 9: -32.8305013, 10: -35.3305210, 11: -37.7012440}

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L = list(chs_in[0][:8192]); R = list(chs_in[1][:8192])
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

def butter_secs(tone3_norm=False):
    secs = []
    for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
        K = math.tan(math.pi * fc / 48000.0); K2 = K*K
        for s in range(order // 2):
            c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
            d = 1.0 + c*K + K2
            a1 = 2.0 * (K2 - 1.0) / d
            a2 = (1.0 - c*K + K2) / d
            if tone3_norm:
                a1f = f32(a1); a2f = f32(a2)
                s_v = f32(1.0 + a2f)
                b0f = f32((s_v + a1f)*0.25) if is_lp else f32((s_v - a1f)*0.25)
                b1f = f32(2.0*b0f) if is_lp else f32(-2.0*b0f)
                secs.append((float(b0f), float(b1f), float(b0f), float(a1f), float(a2f)))
            else:
                b0 = (K2 if is_lp else 1.0) / d
                b1 = (2.0 if is_lp else -2.0) * b0
                secs.append((b0, b1, b0, a1, a2))
    return secs

def filt_vdsp(x_arr, secs):
    c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
    setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
    delay = (ctypes.c_float * (2 * len(secs) + 2))()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return list(ya)

def svesq(arr):
    a = array.array("f", arr)
    res = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(a), 1, ctypes.byref(res), len(a))
    return res.value

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])

for prec in ["f64_all", "f32_all", "f32_svesq_f32", "f32_tone3norm", "f32_plus_1e6_end"]:
    secs = butter_secs(tone3_norm=(prec == "f32_tone3norm"))
    bL = filt_vdsp(L, secs); bR = filt_vdsp(R, secs)
    D = 0.0
    n = 512
    r_d = math.exp(-n / 4800.0)
    r_f = libm.expf(ctypes.c_float(-n / 4800.0))
    pred = array.array("f", [0.0]*(len(L)*2))
    s_hex_errs = []
    for blk in range(16):
        st = blk * n
        if prec == "f64_all":
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
            rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
            d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
            D = r_d * D + (1.0 - r_d) * d_blk
            s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
            sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            isv = f32(1.0 / sv)
        else:
            if prec == "f32_svesq_f32" or prec == "f32_tone3norm" or prec == "f32_plus_1e6_end":
                ef = f32(svesq(L[st:st+n]) + svesq(R[st:st+n]))
                eb = f32(svesq(bL[st:st+n]) + svesq(bR[st:st+n]))
            else:
                ef = f32(sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n)))
                eb = f32(sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n)))
            rf = libm.sqrtf(ctypes.c_float(f32(ef / (2*n))))
            rb = libm.sqrtf(ctypes.c_float(f32(eb / (2*n))))
            rat = f32(f32(rb / f32(rf + f32(1e-6))) + f32(1e-6))
            d_blk = f32(20.0 * libm.log10f(ctypes.c_float(rat)))
            D = f32(f32(r_f * D) + f32(f32(1.0 - r_f) * d_blk))
            s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
            S_lin = libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0)))
            if prec == "f32_plus_1e6_end":
                sv = f32(S_lin * S_safe)
            else:
                sv = f32(S_lin * S_safe)
            isv = f32(1.0 / sv)
        if blk in S_refs:
            s_hex_errs.append((blk, f2u(sv) - S_refs[blk]))
        u = array.array("f", [0.0]*(n*2))
        for i in range(n*2):
            v = f32(in_lf[st*2 + i] * sv)
            if v > cl: v = cl
            elif v < -cl: v = -cl
            u[i] = v
        w = array.array("f", [0.0]*(n*2))
        acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, n*2, 3)
        for i in range(n*2):
            pred[st*2 + i] = f32(w[i] * isv)
    print(f"  {prec:18s}: S_ulp_errs={s_hex_errs}  |  {oracle.fmt_cmp('', oracle.compare_f32(r_lf, pred))}")
