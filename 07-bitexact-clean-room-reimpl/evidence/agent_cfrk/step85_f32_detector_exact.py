"""Step 85: Test PURE FLOAT32 detector arithmetic (D in float32!) against:
1) DC = 1.5 at bs = 64 (blks 22..30)
2) LF sat_only bs = 512 (blks 8..11, especially blk 11!)
3) LF sat_only bs = 256 (blks 17..24)
4) HF sat_only os=0 de=0 bs = 512 (blks 187..202)
5) 32-point rat sweep from step84!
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
acc.vDSP_rmsqv.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
]
acc.vDSP_svesq.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]; libm.sqrtf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float
libm.exp2f.argtypes = [ctypes.c_float]; libm.exp2f.restype = ctypes.c_float
libm.log2f.argtypes = [ctypes.c_float]; libm.log2f.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ov_hf  = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0), ("ControlFreakHF", 6, 0.0)]

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

def get_biquad_out(L_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_arr)
    ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def vdsp_rmsqv(arr, st, n):
    sub = array.array("f", arr[st:st+n])
    out = ctypes.c_float(0.0)
    acc.vDSP_rmsqv(as_f32_ptr(sub), 1, ctypes.byref(out), n)
    return out.value

def vdsp_svesq_sqrt(arr, st, n):
    sub = array.array("f", arr[st:st+n])
    out = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(sub), 1, ctypes.byref(out), n)
    return float(libm.sqrtf(ctypes.c_float(f32(out.value / f32(n)))))

# Collect reference S values for:
# A) DC = 1.5 at bs = 64
N_dc = 2560
s_dc = array.array("f", [1.5]*(N_dc*2))
r_dc = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=64, overrides=ov_sat)
L_dc = array.array("f", [1.5]*N_dc)
ya_dc = get_biquad_out(L_dc)
dc_refs = {}
D_g = 0.0; r64_g = math.exp(-64.0/4800.0)
for blk in range(31):
    st = blk * 64
    rb_g = math.sqrt(sum(ya_dc[i]*ya_dc[i] for i in range(st, st+64))/64.0)
    D_g = r64_g*D_g + (1-r64_g)*(20.0*math.log10(rb_g/(1.5+1e-6)+1e-6))
    if blk >= 22:
        y_ref = r_dc[st*2]
        u0 = f2u(f32(pow(10.0, 0.5*(D_g+30)/20.0)*float(S_safe)))
        for ds in range(-64, 65):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [f32(1.5*sv)]); w = array.array("f", [0.0])
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1, 3)
            if f2u(f32(w[0]*isv)) == f2u(y_ref):
                dc_refs[blk] = u0 + ds; break

# B) system_sounds LF bs=512 (blks 8..11) and bs=256 (blks 17..24)
# C) system_sounds HF bs=512 (blks 187..202)
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
c9 = oracle.read_f32(cap_dir / "08_Tone3.f32")
ch = oracle.deinterleave(c9, 4)
lf_in = oracle.interleave([ch[0], ch[1]])
hf_in = oracle.interleave([ch[2], ch[3]])

r_lf512 = oracle.run_box("ControlFreakLF", lf_in[:12*512*2], 2, block_size=512, overrides=ov_sat)
r_lf256 = oracle.run_box("ControlFreakLF", lf_in[:25*256*2], 2, block_size=256, overrides=ov_sat)
r_hf512 = oracle.run_box("ControlFreakHF", hf_in[:205*512*2], 2, block_size=512, overrides=ov_hf)

def find_exact_S(sub_in, sub_r, u_guess):
    best = (99999, u_guess)
    for ds in range(-48, 49):
        sv = u2f(u_guess+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*len(sub_in))
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(sub_in), 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(len(sub_in))])
        dc = oracle.compare_f32(sub_r, p)["diffs"]
        if dc < best[0]: best = (dc, u_guess+ds)
        if dc == 0: return u_guess+ds, 0
    return best[1], best[0]

def get_refs(L_arr, R_arr, full_in, full_r, bs, blks):
    yaL = get_biquad_out(L_arr)
    yaR = get_biquad_out(R_arr)
    D = 0.0; r = math.exp(-bs/4800.0)
    refs = {}
    for blk in range(max(blks)+1):
        st = blk * bs
        rf = math.sqrt(sum(L_arr[i]*L_arr[i] + R_arr[i]*R_arr[i] for i in range(st, st+bs))/(2*bs))
        rb = math.sqrt(sum(yaL[i]*yaL[i] + yaR[i]*yaR[i] for i in range(st, st+bs))/(2*bs))
        D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
        if blk in blks:
            s_db = max(-5.0, min(0.0, 0.5*(D+30.0)))
            u0 = f2u(f32(pow(10.0, s_db/20.0)*float(S_safe)))
            u_ex, dc = find_exact_S(full_in[st*2:(st+bs)*2], full_r[st*2:(st+bs)*2], u0)
            refs[blk] = (u_ex, dc)
    return yaL, yaR, refs

ya_lf512L, ya_lf512R, refs_lf512 = get_refs(ch[0][:12*512], ch[1][:12*512], lf_in, r_lf512, 512, [8, 9, 10, 11])
ya_lf256L, ya_lf256R, refs_lf256 = get_refs(ch[0][:25*256], ch[1][:25*256], lf_in, r_lf256, 256, list(range(17, 25)))
ya_hf512L, ya_hf512R, refs_hf512 = get_refs(ch[2][:205*512], ch[3][:205*512], hf_in, r_hf512, 512, list(range(187, 203)))

print("Exact S_ref verification (all dc should be 0):")
print("  DC64:", len(dc_refs), "LF512:", [v[1] for v in refs_lf512.values()], "LF256:", [v[1] for v in refs_lf256.values()], "HF512:", [v[1] for v in refs_hf512.values()])

def vdsp_svesq_val(arr, st, n):
    sub = array.array("f", arr[st:st+n])
    out = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(sub), 1, ctypes.byref(out), n)
    return out.value

# Now test candidate FLOAT32 detector variants!
def sim_variant(L_arr, R_arr, yaL, yaR, bs, blks, variant):
    eps = f32(1e-6)
    D = f32(0.0)
    if variant["r_mode"] == "expf":
        r = float(libm.expf(ctypes.c_float(f32(-f32(bs) / f32(0.1 * 48000.0)))))
    elif variant["r_mode"] == "exp_d":
        r = math.exp(-bs / 4800.0)
    elif variant["r_mode"] == "exp_d_f32":
        r = f32(math.exp(-bs / 4800.0))
    one_m_r = f32(1.0 - r) if variant["f32_D"] else (1.0 - r)
    out = {}
    for blk in range(max(blks)+1):
        st = blk * bs
        if variant["rms"] == "svesq_f32":
            ef = f32(vdsp_svesq_val(L_arr, st, bs) + vdsp_svesq_val(R_arr, st, bs))
            eb = f32(vdsp_svesq_val(yaL, st, bs) + vdsp_svesq_val(yaR, st, bs))
            rf = float(libm.sqrtf(ctypes.c_float(f32(ef / f32(2*bs)))))
            rb = float(libm.sqrtf(ctypes.c_float(f32(eb / f32(2*bs)))))
        elif variant["rms"] == "rmsqv_avg":
            rf = f32(0.5 * f32(vdsp_rmsqv(L_arr, st, bs) + vdsp_rmsqv(R_arr, st, bs)))
            rb = f32(0.5 * f32(vdsp_rmsqv(yaL, st, bs) + vdsp_rmsqv(yaR, st, bs)))
        elif variant["rms"] == "svesq_mean":
            ef = f32(f32(vdsp_svesq_val(L_arr, st, bs) / f32(bs)) + f32(vdsp_svesq_val(R_arr, st, bs) / f32(bs)))
            eb = f32(f32(vdsp_svesq_val(yaL, st, bs) / f32(bs)) + f32(vdsp_svesq_val(yaR, st, bs) / f32(bs)))
            rf = float(libm.sqrtf(ctypes.c_float(f32(0.5 * ef))))
            rb = float(libm.sqrtf(ctypes.c_float(f32(0.5 * eb))))
        else:
            rf = math.sqrt(sum(L_arr[i]*L_arr[i] + R_arr[i]*R_arr[i] for i in range(st, st+bs))/(2*bs))
            rb = math.sqrt(sum(yaL[i]*yaL[i] + yaR[i]*yaR[i] for i in range(st, st+bs))/(2*bs))
            if variant["rms"] == "f64_cast":
                rf = f32(rf); rb = f32(rb)

        if variant["db"] == "log10f":
            rat = f32(f32(rb / f32(rf + eps)) + eps)
            d_blk = f32(20.0 * float(libm.log10f(ctypes.c_float(rat))))
        elif variant["db"] == "log10f_d":
            rat = rb / (rf + 1e-6) + 1e-6
            d_blk = f32(20.0 * math.log10(rat))
        else:
            rat = rb / (rf + 1e-6) + 1e-6
            d_blk = 20.0 * math.log10(rat)

        if variant["f32_D"]:
            if variant["smooth"] == "mul_add":
                D = f32(f32(r * D) + f32(one_m_r * d_blk))
            elif variant["smooth"] == "fma1":
                D = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(D), ctypes.c_float(f32(one_m_r * d_blk))))
            elif variant["smooth"] == "fma2":
                D = float(libm.fmaf(ctypes.c_float(one_m_r), ctypes.c_float(d_blk), ctypes.c_float(f32(r * D))))
            elif variant["smooth"] == "diff_fma":
                D = float(libm.fmaf(ctypes.c_float(one_m_r), ctypes.c_float(f32(d_blk - D)), ctypes.c_float(D)))
            elif variant["smooth"] == "diff_add":
                D = f32(D + f32(one_m_r * f32(d_blk - D)))
            elif variant["smooth"] == "d_sub_r":
                D = f32(d_blk + f32(r * f32(D - d_blk)))
            elif variant["smooth"] == "d_sub_r_fma":
                D = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(f32(D - d_blk)), ctypes.c_float(d_blk)))
        else:
            D = r * D + one_m_r * d_blk

        if blk in blks:
            if variant["pow"] == "powf":
                s_db = max(f32(-5.0), min(f32(0.0), f32(0.5 * f32(D + 30.0))))
                s_det = float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))))
                sv = f32(s_det * float(S_safe))
            elif variant["pow"] == "powf_005":
                s_db = max(f32(-5.0), min(f32(0.0), f32(0.5 * f32(D + 30.0))))
                s_det = float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db * f32(0.05)))))
                sv = f32(s_det * float(S_safe))
            elif variant["pow"] == "expf":
                s_db = max(f32(-5.0), min(f32(0.0), f32(0.5 * f32(D + 30.0))))
                s_det = float(libm.expf(ctypes.c_float(f32(s_db * f32(math.log(10.0)/20.0)))))
                sv = f32(s_det * float(S_safe))
            else:
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                s_det = pow(10.0, s_db / 20.0)
                sv = f32(s_det * float(S_safe))
            out[blk] = f2u(sv)
    return out

variants = [
    ("f64_base",      dict(r_mode="expf", rms="f64",       db="f64",    f32_D=False, smooth="mul_add",     pow="f64")),
    ("f32_mul_add",   dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="mul_add",     pow="powf")),
    ("f32_fma1",      dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="fma1",        pow="powf")),
    ("f32_fma2",      dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="fma2",        pow="powf")),
    ("f32_diff_fma",  dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="diff_fma",    pow="powf")),
    ("f32_diff_add",  dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="diff_add",    pow="powf")),
    ("f32_d_sub_r",   dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="d_sub_r",     pow="powf")),
    ("f32_d_sub_rf",  dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="d_sub_r_fma", pow="powf")),
    ("f32_expf_pow",  dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="fma1",        pow="expf")),
    ("f32_pow005",    dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="fma1",        pow="powf_005")),
    ("f32_rmsqv_avg", dict(r_mode="expf", rms="rmsqv_avg", db="log10f", f32_D=True,  smooth="fma1",        pow="powf")),
    ("f32_svesq_mn",  dict(r_mode="expf", rms="svesq_mean",db="log10f", f32_D=True,  smooth="fma1",        pow="powf")),
    ("f32_expd_f32",  dict(r_mode="exp_d_f32", rms="svesq_f32", db="log10f", f32_D=True, smooth="fma1",    pow="powf")),
    ("f32_f64pow",    dict(r_mode="expf", rms="svesq_f32", db="log10f", f32_D=True,  smooth="fma1",        pow="f64")),
]

for name, v in variants:
    o_dc  = sim_variant(L_dc, L_dc, ya_dc, ya_dc, 64, list(dc_refs.keys()), v)
    o_l5  = sim_variant(ch[0][:12*512], ch[1][:12*512], ya_lf512L, ya_lf512R, 512, list(refs_lf512.keys()), v)
    o_l2  = sim_variant(ch[0][:25*256], ch[1][:25*256], ya_lf256L, ya_lf256R, 256, list(refs_lf256.keys()), v)
    o_h5  = sim_variant(ch[2][:205*512], ch[3][:205*512], ya_hf512L, ya_hf512R, 512, list(refs_hf512.keys()), v)
    e_dc = [o_dc[k] - dc_refs[k] for k in sorted(dc_refs)]
    e_l5 = [o_l5[k] - refs_lf512[k][0] for k in sorted(refs_lf512)]
    e_l2 = [o_l2[k] - refs_lf256[k][0] for k in sorted(refs_lf256)]
    e_h5 = [o_h5[k] - refs_hf512[k][0] for k in sorted(refs_hf512)]
    m_dc = max(abs(x) for x in e_dc)
    m_l5 = max(abs(x) for x in e_l5)
    m_l2 = max(abs(x) for x in e_l2)
    m_h5 = max(abs(x) for x in e_h5)
    print(f"{name:14s}: DC64={m_dc:2d} {e_dc[:4]} | LF512={m_l5:2d} {e_l5} | LF256={m_l2:2d} {e_l2[:4]} | HF512={m_h5:2d} {e_h5[:6]}")
