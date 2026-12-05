"""Step 75: Test ALL r_blk / alpha / D / d_blk / f32-f64 variants against ALL 28 EXACT uint32 S_ref targets
(bs=256 LF blk 17..24 + bs=512 LF blk 8..11 + bs=512 HF blk 187..202)!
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
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.expf.argtypes   = [ctypes.c_float]; libm.expf.restype   = ctypes.c_float
libm.powf.argtypes   = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes  = [ctypes.c_float]; libm.sqrtf.restype  = ctypes.c_float
libm.log10.argtypes  = [ctypes.c_double]; libm.log10.restype  = ctypes.c_double
libm.exp.argtypes    = [ctypes.c_double]; libm.exp.restype    = ctypes.c_double
libm.pow.argtypes    = [ctypes.c_double, ctypes.c_double]; libm.pow.restype = ctypes.c_double

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L_lf = list(chs_in[0][:26*256]); R_lf = list(chs_in[1][:26*256])
L_hf = list(chs_in[2][:203*512]); R_hf = list(chs_in[3][:203*512])

# First extract exact uint32 S_ref for bs=256 LF blk 17..24!
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
S_safe = f32(1.0 + f32(1e-6))

in_lf256 = oracle.interleave([chs_in[0][:26*256], chs_in[1][:26*256]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_256 = oracle.run_box("ControlFreakLF", in_lf256, 2, block_size=256, overrides=ov_lf_sat)

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0) / d
        b1 = (2.0 if is_lp else -2.0) * b0
        a1 = 2.0 * (K2 - 1.0) / d
        a2 = (1.0 - c*K + K2) / d
        secs.extend([b0, b1, b0, a1, a2])
c_arr = (ctypes.c_double * 15)(*secs)
def filt_vdsp(x_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

bL_lf = filt_vdsp(L_lf); bR_lf = filt_vdsp(R_lf)
bL_hf = filt_vdsp(L_hf); bR_hf = filt_vdsp(R_hf)

LF256_REFS = {}
D = 0.0; r256 = math.exp(-256/4800.0)
for blk in range(25):
    st = blk * 256
    ef = sum(L_lf[i]*L_lf[i] + R_lf[i]*R_lf[i] for i in range(st, st+256))
    eb = sum(bL_lf[i]*bL_lf[i] + bR_lf[i]*bR_lf[i] for i in range(st, st+256))
    rf = math.sqrt(ef / 512.0); rb = math.sqrt(eb / 512.0)
    D = r256 * D + (1.0 - r256) * (20.0 * math.log10(rb / (rf + 1e-6) + 1e-6))
    if 17 <= blk <= 24:
        s0 = f32(pow(10.0, 0.5*(D+30)/20.0) * float(S_safe))
        u0 = f2u(s0); sub_in = in_lf256[st*2:(st+256)*2]; sub_r = r_256[st*2:(st+256)*2]
        for ds in range(-16, 17):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            u = array.array("f", [max(-cl, min(cl, f32(x * sv))) for x in sub_in])
            w = array.array("f", [0.0]*512)
            acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 512, 3)
            p = array.array("f", [f32(w[i] * isv) for i in range(512)])
            if oracle.compare_f32(sub_r, p)["diffs"] == 0:
                LF256_REFS[blk] = u0 + ds; break

LF512_REFS = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
HF512_REFS = {
    187: 0x3f173d43, 188: 0x3f1f9ace, 189: 0x3f27bc12, 190: 0x3f325646,
    191: 0x3f3b6081, 192: 0x3f42eec1, 193: 0x3f48aa2b, 194: 0x3f4bc866,
    195: 0x3f4d09cd, 196: 0x3f4bb6c8, 197: 0x3f4966c6, 198: 0x3f46bb03,
    199: 0x3f43c3da, 200: 0x3f40f97e, 201: 0x3f3d1dcf, 202: 0x3f3a5c4a,
}
print(f"Loaded {len(LF256_REFS)} + {len(LF512_REFS)} + {len(HF512_REFS)} = 28 exact uint32 targets!")

# Test candidate smoother & precision formulas on ALL 28 targets!
def eval_variant(name, step_fn):
    def run_set(L, R, bL, bR, bs, refs):
        D = 0.0; errs = []
        for blk in range(max(refs.keys()) + 1):
            st = blk * bs
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+bs))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+bs))
            rf = math.sqrt(ef / (2.0 * bs)); rb = math.sqrt(eb / (2.0 * bs))
            D, sv = step_fn(D, rf, rb, bs)
            if blk in refs:
                errs.append(f2u(sv) - refs[blk])
        return errs
    e256 = run_set(L_lf, R_lf, bL_lf, bR_lf, 256, LF256_REFS)
    e512 = run_set(L_lf, R_lf, bL_lf, bR_lf, 512, LF512_REFS)
    ehf  = run_set(L_hf, R_hf, bL_hf, bR_hf, 512, HF512_REFS)
    nz = sum(1 for v in e256 + e512 + ehf if v != 0)
    mx = max(abs(v) for v in e256 + e512 + ehf)
    print(f"  {name:34s}: nz={nz:2d}/28 max={mx:3d} | 256={e256} | 512={e512} | HF[:6]={ehf[:6]}")

# 1. Baseline f64
def v_f64(D, rf, rb, bs):
    r = math.exp(-bs / 4800.0)
    d = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
    D = r * D + (1.0 - r) * d
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    return D, f32(pow(10.0, s_db / 20.0) * float(S_safe))

# 2. r = expf(-bs / 4800.0f), D in f64
def v_expf_r_f64D(D, rf, rb, bs):
    r = float(libm.expf(ctypes.c_float(-bs / 4800.0)))
    d = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
    D = r * D + (1.0 - r) * d
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    return D, f32(pow(10.0, s_db / 20.0) * float(S_safe))

# 3. D += f32(1 - expf(-bs/4800)) * (d - D) in f32!
def v_f32_alpha_D(D, rf, rb, bs):
    r = libm.expf(ctypes.c_float(-bs / 4800.0))
    a = f32(1.0 - r)
    d = f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(f32(rb) / f32(f32(rf) + f32(1e-6))) + f32(1e-6)))))
    D = f32(D + f32(a * f32(d - D)))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)

# 4. D = r*D + (1-r)*d in f32, with f32(d) and f32(r)
def v_f32_rD(D, rf, rb, bs):
    r = libm.expf(ctypes.c_float(-bs / 4800.0))
    a = f32(1.0 - r)
    d = f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(f32(rb) / f32(f32(rf) + f32(1e-6))) + f32(1e-6)))))
    D = f32(f32(r * D) + f32(a * d))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)

# 5. D = r*D + (1-r)*d in f64, BUT r = exp(-1/(0.1*48000)) applied bs times per sample (D_f32 per sample!!)!
def v_persamp_f32(D, rf, rb, bs):
    r1 = libm.expf(ctypes.c_float(-1.0 / 4800.0))
    a1 = f32(1.0 - r1)
    d = f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(f32(rb) / f32(f32(rf) + f32(1e-6))) + f32(1e-6)))))
    for _ in range(bs):
        D = f32(f32(r1 * D) + f32(a1 * d))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)

# 6. WAIT A SECOND! What if D is updated with a = 1 - exp(-bs/4800) in f64, OR r = expf(-1/4800)**bs?
# Wait: earlier expf(-1/4800)**512 was -553 ULP off! What about r_f32 = expf(-bs / 4800.0f) AND a = 1 - r_f32 in f64, D = D + a*(d - D) in f64?!
# Wait: what if `1e-6f` in `rb / (rf + 1e-6f) + 1e-6f` is `1e-6f` AND `d_blk` is `f32`, `D` is `f64`?
def v_f32_rf_rb_f64_D(D, rf, rb, bs):
    r = float(libm.expf(ctypes.c_float(-bs / 4800.0)))
    d = float(f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(f32(rb) / f32(f32(rf) + f32(1e-6))) + f32(1e-6))))))
    D = r * D + (1.0 - r) * d
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    return D, f32(pow(10.0, s_db / 20.0) * float(S_safe))

# 7. WAIT A SECOND!! WHAT ABOUT `r = exp(-bs / (tau * 48000))` WITH `bs` = `bs` vs `bs + 1` vs `r` COMPUTED IN DOUBLE WITH FMA `fmaf`?!
def v_f32_fma_D(D, rf, rb, bs):
    r = libm.expf(ctypes.c_float(-bs / 4800.0))
    a = f32(1.0 - r)
    d = f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(f32(rb) / f32(f32(rf) + f32(1e-6))) + f32(1e-6)))))
    D = f32(float(a)*float(d) + float(f32(r * D)))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)

# 8. WHAT ABOUT `r = exp(-bs / 4800.0)` IN DOUBLE, `D` IN DOUBLE, BUT `d = 20*log10(rb/(rf+1e-6) + 1e-6)` HAS DIFFERENT `1e-6` (e.g. `1e-6f` = 0x358637bd)?
# No, 1e-6f differs by 2.5e-15.
# WAIT A SECOND!! WHAT ABOUT `D_init` OR **`r = 1.0 - (1.0 - exp(-bs/4800))`** OR **A 1-POLE FILTER WITH `b0 = 1 - r, a1 = -r` IN FLOAT32 (TDF-II!)**?!
# WAIT: What about **`D = f32(r * D + (1-r) * d)` where `r = exp(-bs/4800)` in f64 -> cast to f32, `a = 1 - r` in f64 -> cast to f32**?!
def v_f32_D_f64_ra(D, rf, rb, bs):
    r = f32(math.exp(-bs / 4800.0))
    a = f32(1.0 - math.exp(-bs / 4800.0))
    d = f32(20.0 * math.log10(rb / (rf + 1e-6) + 1e-6))
    D = f32(f32(r * D) + f32(a * d))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(pow(10.0, float(s_db) / 20.0) * float(S_safe))

def v_f32_D_f64_ra_alpha(D, rf, rb, bs):
    a = f32(1.0 - math.exp(-bs / 4800.0))
    d = f32(20.0 * math.log10(rb / (rf + 1e-6) + 1e-6))
    D = f32(D + f32(a * f32(d - D)))
    s_db = max(-5.0, min(0.0, f32(0.5 * f32(D + 30.0))))
    return D, f32(pow(10.0, float(s_db) / 20.0) * float(S_safe))

for name, fn in [
    ("v_f64",                 v_f64),
    ("v_expf_r_f64D",         v_expf_r_f64D),
    ("v_f32_alpha_D",         v_f32_alpha_D),
    ("v_f32_rD",              v_f32_rD),
    ("v_f32_fma_D",           v_f32_fma_D),
    ("v_f32_rf_rb_f64_D",     v_f32_rf_rb_f64_D),
    ("v_f32_D_f64_ra",        v_f32_D_f64_ra),
    ("v_f32_D_f64_ra_alpha",  v_f32_D_f64_ra_alpha),
]:
    eval_variant(name, fn)
