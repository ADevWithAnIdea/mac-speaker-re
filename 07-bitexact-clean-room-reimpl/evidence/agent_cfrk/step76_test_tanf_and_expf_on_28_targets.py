"""Step 76: Test float32 tanf/sinf/rbj/bilinear det_bq + expf(-bs/(tau*sr)) variants on ALL 28 targets!"""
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
libm.tanf.argtypes = [ctypes.c_float]; libm.tanf.restype = ctypes.c_float
libm.sinf.argtypes = [ctypes.c_float]; libm.sinf.restype = ctypes.c_float
libm.cosf.argtypes = [ctypes.c_float]; libm.cosf.restype = ctypes.c_float
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]; libm.sqrtf.restype = ctypes.c_float

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L_lf = list(chs_in[0][:26*256]); R_lf = list(chs_in[1][:26*256])
L_hf = list(chs_in[2][:203*512]); R_hf = list(chs_in[3][:203*512])

c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
S_safe = f32(1.0 + f32(1e-6))

# Recompute LF256_REFS quickly
in_lf256 = oracle.interleave([chs_in[0][:26*256], chs_in[1][:26*256]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_256 = oracle.run_box("ControlFreakLF", in_lf256, 2, block_size=256, overrides=ov_lf_sat)

def make_secs(mode):
    secs = []
    PIf = f32(math.pi)
    for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
        if mode == "f64_bilin":
            K = math.tan(math.pi * fc / 48000.0); K2 = K*K
            for s in range(order // 2):
                c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
                d = 1.0 + c*K + K2
                b0 = (K2 if is_lp else 1.0) / d
                b1 = (2.0 if is_lp else -2.0) * b0
                a1 = 2.0 * (K2 - 1.0) / d
                a2 = (1.0 - c*K + K2) / d
                secs.extend([b0, b1, b0, a1, a2])
        elif mode == "f32_bilin":
            K = libm.tanf(ctypes.c_float(f32(f32(PIf * f32(fc)) / f32(48000.0))))
            K2 = f32(K * K)
            for s in range(order // 2):
                c = f32(2.0 * libm.sinf(ctypes.c_float(f32(PIf * (2*s + 1) / (2.0 * order)))))
                d = f32(f32(1.0 + f32(c * K)) + K2)
                b0 = f32((K2 if is_lp else 1.0) / d)
                b1 = f32((2.0 if is_lp else -2.0) * b0)
                a1 = f32(f32(2.0 * f32(K2 - 1.0)) / d)
                a2 = f32(f32(f32(1.0 - f32(c * K)) + K2) / d)
                secs.extend([float(b0), float(b1), float(b0), float(a1), float(a2)])
        elif mode == "f32_rbj":
            w0 = f32(f32(2.0 * PIf * f32(fc)) / f32(48000.0))
            cw = libm.cosf(ctypes.c_float(w0)); sw = libm.sinf(ctypes.c_float(w0))
            for s in range(order // 2):
                Q = f32(1.0 / f32(2.0 * libm.sinf(ctypes.c_float(f32(PIf * (2*s + 1) / (2.0 * order))))))
                alpha = f32(sw / f32(2.0 * Q))
                a0 = f32(1.0 + alpha)
                if is_lp:
                    b0 = f32(f32(f32(1.0 - cw) * 0.5) / a0); b1 = f32(f32(1.0 - cw) / a0)
                else:
                    b0 = f32(f32(f32(1.0 + cw) * 0.5) / a0); b1 = f32(f32(-(1.0 + cw)) / a0)
                a1 = f32(f32(-2.0 * cw) / a0); a2 = f32(f32(1.0 - alpha) / a0)
                secs.extend([float(b0), float(b1), float(b0), float(a1), float(a2)])
    return secs

def filt_vdsp(x_arr, secs):
    c_arr = (ctypes.c_double * 15)(*secs)
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

# Exact LF256_REFS
secs_0 = make_secs("f64_bilin")
bLl0, bRl0 = filt_vdsp(L_lf, secs_0), filt_vdsp(R_lf, secs_0)
LF256_REFS = {}
D = 0.0; r256 = math.exp(-256/4800.0)
for blk in range(25):
    st = blk * 256
    ef = sum(L_lf[i]*L_lf[i] + R_lf[i]*R_lf[i] for i in range(st, st+256))
    eb = sum(bLl0[i]*bLl0[i] + bRl0[i]*bRl0[i] for i in range(st, st+256))
    D = r256 * D + (1.0 - r256) * (20.0 * math.log10(math.sqrt(eb/512) / (math.sqrt(ef/512) + 1e-6) + 1e-6))
    if 17 <= blk <= 24:
        u0 = f2u(f32(pow(10.0, 0.5*(D+30)/20.0) * float(S_safe)))
        sub_in = in_lf256[st*2:(st+256)*2]; sub_r = r_256[st*2:(st+256)*2]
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

# Print exact r values for expf(-bs/4800) vs exp(-bs/4800) vs 1 - expf!
for bs in [256, 512]:
    rd = math.exp(-bs / 4800.0)
    rf = libm.expf(ctypes.c_float(f32(-bs / 4800.0)))
    rf2 = libm.expf(ctypes.c_float(f32(f32(-bs) / f32(f32(0.1) * 48000.0))))
    print(f"  bs={bs}: r_d={rd:.10f}, expf(-bs/4800)={rf:.10f} ({hex(f2u(rf))}), expf(-bs/(0.1f*sr))={rf2:.10f} ({hex(f2u(rf2))})")

for fmode in ["f64_bilin", "f32_bilin", "f32_rbj"]:
    secs = make_secs(fmode)
    bLl, bRl = filt_vdsp(L_lf, secs), filt_vdsp(R_lf, secs)
    bLh, bRh = filt_vdsp(L_hf, secs), filt_vdsp(R_hf, secs)
    for r_tag, r_fn in [
        ("exp_d",   lambda bs: math.exp(-bs / 4800.0)),
        ("expf_f",  lambda bs: float(libm.expf(ctypes.c_float(f32(-bs / 4800.0))))),
        ("expf_d1", lambda bs: float(u2f(f2u(libm.expf(ctypes.c_float(f32(-bs / 4800.0)))) + 1))),
    ]:
        def run_s(L, R, bL, bR, bs, refs):
            D = 0.0; r = r_fn(bs); errs = []
            for blk in range(max(refs.keys()) + 1):
                st = blk * bs
                ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+bs))
                eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+bs))
                rf = math.sqrt(ef / (2.0 * bs)); rb = math.sqrt(eb / (2.0 * bs))
                d = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
                D = r * D + (1.0 - r) * d
                if blk in refs:
                    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                    sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
                    errs.append(f2u(sv) - refs[blk])
            return errs
        e256 = run_s(L_lf, R_lf, bLl, bRl, 256, LF256_REFS)
        e512 = run_s(L_lf, R_lf, bLl, bRl, 512, LF512_REFS)
        ehf  = run_s(L_hf, R_hf, bLh, bRh, 512, HF512_REFS)
        nz = sum(1 for v in e256 + e512 + ehf if v != 0)
        mx = max(abs(v) for v in e256 + e512 + ehf)
        print(f"  {fmode:10s} {r_tag:8s}: nz={nz:2d}/28 max={mx:2d} | 256={e256} | 512={e512} | HF[:6]={ehf[:6]}")
