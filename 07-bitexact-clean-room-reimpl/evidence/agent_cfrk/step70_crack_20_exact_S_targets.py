"""Step 70: Systematic sweep of ALL detector details against ALL 20 EXACT uint32 S_ref targets
(LF blk 8..11 + HF blk 187..202) to hit 0/20 (0 ULP on ALL 1,226,268 samples of LF & HF sat_only)!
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
acc.vDSP_svesq.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
acc.vDSP_rmsqv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]; libm.sqrtf.restype = ctypes.c_float
libm.__exp10f.argtypes = [ctypes.c_float]; libm.__exp10f.restype = ctypes.c_float
libm.__exp10.argtypes = [ctypes.c_double]; libm.__exp10.restype = ctypes.c_double

LF_REFS = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
HF_REFS = {
    187: 0x3f173d43, 188: 0x3f1f9ace, 189: 0x3f27bc12, 190: 0x3f325646,
    191: 0x3f3b6081, 192: 0x3f42eec1, 193: 0x3f48aa2b, 194: 0x3f4bc866,
    195: 0x3f4d09cd, 196: 0x3f4bb6c8, 197: 0x3f4966c6, 198: 0x3f46bb03,
    199: 0x3f43c3da, 200: 0x3f40f97e, 201: 0x3f3d1dcf, 202: 0x3f3a5c4a,
}

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L_lf = list(chs_in[0][:12*512]); R_lf = list(chs_in[1][:12*512])
L_hf = list(chs_in[2][:203*512]); R_hf = list(chs_in[3][:203*512])

def butter_sec(order, s, fc, is_lp, cast_f32=False, tone3_norm=False):
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
    d = 1.0 + c*K + K2
    a1 = 2.0 * (K2 - 1.0) / d
    a2 = (1.0 - c*K + K2) / d
    if tone3_norm:
        a1f = f32(a1); a2f = f32(a2)
        sv = f32(1.0 + a2f)
        b0f = f32((sv + a1f)*0.25) if is_lp else f32((sv - a1f)*0.25)
        b1f = f32(2.0*b0f) if is_lp else f32(-2.0*b0f)
        return (float(b0f), float(b1f), float(b0f), float(a1f), float(a2f))
    b0 = (K2 if is_lp else 1.0) / d
    b1 = (2.0 if is_lp else -2.0) * b0
    sec = (b0, b1, b0, a1, a2)
    return tuple(float(f32(v)) for v in sec) if cast_f32 else sec

def rbj_sec(fc, Q, is_lp):
    w0 = 2.0 * math.pi * fc / 48000.0
    cw = math.cos(w0); sw = math.sin(w0)
    alpha = sw / (2.0 * Q)
    a0 = 1.0 + alpha
    if is_lp:
        b0 = (1.0 - cw) * 0.5 / a0; b1 = (1.0 - cw) / a0; b2 = b0
    else:
        b0 = (1.0 + cw) * 0.5 / a0; b1 = -(1.0 + cw) / a0; b2 = b0
    a1 = -2.0 * cw / a0; a2 = (1.0 - alpha) / a0
    return (b0, b1, b2, a1, a2)

def filt_vdsp(x_arr, secs):
    c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
    setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
    delay = (ctypes.c_float * (2 * len(secs) + 2))()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def filt_f64(x_arr, secs):
    y = [float(v) for v in x_arr]
    for b0, b1, b2, a1, a2 in secs:
        z1 = 0.0; z2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            o = b0*xi + z1
            z1 = b1*xi - a1*o + z2
            z2 = b2*xi - a2*o
            out[i] = o
        y = out
    return array.array("f", [f32(v) for v in y])

# Also test 3-tier biquad via a fast inline C snippet? No, first check if biquad coeffs/order OR RMS/D precision matters!
# Note: we can check `stage09_cfrk.c`'s own 3-tier biquad or pure-python on HF [0..203*512]!
# Wait: pure python on 103,936 samples takes ~0.15s for vdsp, ~2s for f64. Let's test fast C-backed vDSP variants first!

S_safe = f32(1.0 + f32(1e-6))

def score_detector(bL_lf, bR_lf, bL_hf, bR_hf, mode="f64"):
    def run_one(L, R, bL, bR, refs):
        D = 0.0; n = 512
        r_d = math.exp(-n / 4800.0)
        r_f = float(libm.expf(ctypes.c_float(-n / 4800.0)))
        errs = {}
        for blk in range(max(refs.keys()) + 1):
            st = blk * n
            if mode == "f64":
                ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
                eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
                rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
                d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            elif mode == "svesq_f64":
                aL = array.array("f", L[st:st+n]); aR = array.array("f", R[st:st+n])
                abL = array.array("f", bL[st:st+n]); abR = array.array("f", bR[st:st+n])
                v1 = ctypes.c_float(); v2 = ctypes.c_float(); v3 = ctypes.c_float(); v4 = ctypes.c_float()
                acc.vDSP_svesq(as_f32_ptr(aL), 1, ctypes.byref(v1), n)
                acc.vDSP_svesq(as_f32_ptr(aR), 1, ctypes.byref(v2), n)
                acc.vDSP_svesq(as_f32_ptr(abL), 1, ctypes.byref(v3), n)
                acc.vDSP_svesq(as_f32_ptr(abR), 1, ctypes.byref(v4), n)
                ef = float(v1.value) + float(v2.value)
                eb = float(v3.value) + float(v4.value)
                rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
                d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            elif mode == "rmsqv_avg_f64":
                # 0.5 * (rmsqv(L) + rmsqv(R))?
                aL = array.array("f", L[st:st+n]); aR = array.array("f", R[st:st+n])
                abL = array.array("f", bL[st:st+n]); abR = array.array("f", bR[st:st+n])
                v1 = ctypes.c_float(); v2 = ctypes.c_float(); v3 = ctypes.c_float(); v4 = ctypes.c_float()
                acc.vDSP_rmsqv(as_f32_ptr(aL), 1, ctypes.byref(v1), n)
                acc.vDSP_rmsqv(as_f32_ptr(aR), 1, ctypes.byref(v2), n)
                acc.vDSP_rmsqv(as_f32_ptr(abL), 1, ctypes.byref(v3), n)
                acc.vDSP_rmsqv(as_f32_ptr(abR), 1, ctypes.byref(v4), n)
                rf = math.sqrt(0.5*(v1.value**2 + v2.value**2))
                rb = math.sqrt(0.5*(v3.value**2 + v4.value**2))
                d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            elif mode == "svesq_f32_dblk_f64_D":
                aL = array.array("f", L[st:st+n]); aR = array.array("f", R[st:st+n])
                abL = array.array("f", bL[st:st+n]); abR = array.array("f", bR[st:st+n])
                v1 = ctypes.c_float(); v2 = ctypes.c_float(); v3 = ctypes.c_float(); v4 = ctypes.c_float()
                acc.vDSP_svesq(as_f32_ptr(aL), 1, ctypes.byref(v1), n)
                acc.vDSP_svesq(as_f32_ptr(aR), 1, ctypes.byref(v2), n)
                acc.vDSP_svesq(as_f32_ptr(abL), 1, ctypes.byref(v3), n)
                acc.vDSP_svesq(as_f32_ptr(abR), 1, ctypes.byref(v4), n)
                rf = libm.sqrtf(ctypes.c_float(f32(f32(v1.value + v2.value) / (2*n))))
                rb = libm.sqrtf(ctypes.c_float(f32(f32(v3.value + v4.value) / (2*n))))
                rat = f32(f32(rb / f32(rf + f32(1e-6))) + f32(1e-6))
                d_blk = float(f32(20.0 * libm.log10f(ctypes.c_float(rat))))
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            elif mode == "f32_all":
                ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
                eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
                rf = libm.sqrtf(ctypes.c_float(f32(ef / (2*n))))
                rb = libm.sqrtf(ctypes.c_float(f32(eb / (2*n))))
                rat = f32(f32(rb / f32(rf + f32(1e-6))) + f32(1e-6))
                d_blk = f32(20.0 * libm.log10f(ctypes.c_float(rat)))
                D = f32(f32(r_f * D) + f32(f32(1.0 - r_f) * d_blk))
                s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
                sv = f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)
            elif mode == "f64_power_1e12":
                ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n)) / (2*n)
                eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n)) / (2*n)
                d_blk = 10.0 * math.log10(eb / (ef + 1e-12) + 1e-12)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            elif mode == "f64_ratio_no_1e6_den":
                ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
                eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
                rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
                d_blk = 20.0 * math.log10((rb + 1e-6*rf) / (rf + 1e-6) + 1e-12)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            if blk in refs:
                errs[blk] = f2u(sv) - refs[blk]
        return errs
    e_lf = run_one(L_lf, R_lf, bL_lf, bR_lf, LF_REFS)
    e_hf = run_one(L_hf, R_hf, bL_hf, bR_hf, HF_REFS)
    lf_list = [e_lf[k] for k in sorted(LF_REFS)]
    hf_list = [e_hf[k] for k in sorted(HF_REFS)]
    nz = sum(1 for v in lf_list + hf_list if v != 0)
    mx = max(abs(v) for v in lf_list + hf_list)
    return nz, mx, lf_list, hf_list

# 1. Test filter definitions & section orders!
print("=== 1. FILTER DEFINITION & SECTION ORDER SWEEP (f64 RMS/D) ===")
filter_variants = [
    ("bilin_d [HP0,HP1,LP]",   [butter_sec(4,0,7000,False), butter_sec(4,1,7000,False), butter_sec(2,0,13000,True)]),
    ("bilin_d [HP1,HP0,LP]",   [butter_sec(4,1,7000,False), butter_sec(4,0,7000,False), butter_sec(2,0,13000,True)]),
    ("bilin_d [LP,HP0,HP1]",   [butter_sec(2,0,13000,True), butter_sec(4,0,7000,False), butter_sec(4,1,7000,False)]),
    ("bilin_f [HP0,HP1,LP]",   [butter_sec(4,0,7000,False,True), butter_sec(4,1,7000,False,True), butter_sec(2,0,13000,True,True)]),
    ("tone3_n [HP0,HP1,LP]",   [butter_sec(4,0,7000,False,False,True), butter_sec(4,1,7000,False,False,True), butter_sec(2,0,13000,True,False,True)]),
    ("rbj_d   [HP0,HP1,LP]",   [rbj_sec(7000, 1/(2*math.sin(math.pi/8)), False), rbj_sec(7000, 1/(2*math.sin(3*math.pi/8)), False), rbj_sec(13000, 1/math.sqrt(2), True)]),
]
for name, secs in filter_variants:
    bLl = filt_vdsp(L_lf, secs); bRl = filt_vdsp(R_lf, secs)
    bLh = filt_vdsp(L_hf, secs); bRh = filt_vdsp(R_hf, secs)
    nz, mx, lf_l, hf_l = score_detector(bLl, bRl, bLh, bRh, "f64")
    print(f"  {name:24s}: nz={nz:2d}/20 max={mx:2d} | LF={lf_l} | HF[:8]={hf_l[:8]}")

# Also test f64 filter (no vDSP_biquad quantization!)
secs0 = filter_variants[0][1]
bLl_64 = filt_f64(L_lf, secs0); bRl_64 = filt_f64(R_lf, secs0)
bLh_64 = filt_f64(L_hf, secs0); bRh_64 = filt_f64(R_hf, secs0)
nz, mx, lf_l, hf_l = score_detector(bLl_64, bRl_64, bLh_64, bRh_64, "f64")
print(f"  {'f64_tdf2 [HP0,HP1,LP]':24s}: nz={nz:2d}/20 max={mx:2d} | LF={lf_l} | HF[:8]={hf_l[:8]}")

# 2. Test RMS / d_blk / D precision modes with best filter!
print("\n=== 2. RMS / d_blk / D PRECISION SWEEP ===")
bLl = filt_vdsp(L_lf, secs0); bRl = filt_vdsp(R_lf, secs0)
bLh = filt_vdsp(L_hf, secs0); bRh = filt_vdsp(R_hf, secs0)
for mode in ["f64", "svesq_f64", "rmsqv_avg_f64", "svesq_f32_dblk_f64_D", "f32_all", "f64_power_1e12"]:
    nz, mx, lf_l, hf_l = score_detector(bLl, bRl, bLh, bRh, mode)
    print(f"  {mode:24s}: nz={nz:2d}/20 max={mx:2d} | LF={lf_l} | HF[:8]={hf_l[:8]}")
