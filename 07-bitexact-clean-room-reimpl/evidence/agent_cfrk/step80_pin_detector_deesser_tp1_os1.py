"""Step 80:
1) DeEsser X-ray with SAFE A=3.0 & A=5.0 -> exact 32-bit hex of ALL 5 boost & 5 pre coeffs -> test 0 ULP on flavor=0 AND HF sat_only os=0 de=12!
2) Detector 6-frequency integer-cycle sine test against f32/f64/Q-variants -> find EXACT 0-ULP detector!
3) Compare u_ex vs OS1_HALF tap-by-tap -> check if upsampler == downsampler!
4) Inspect 48-tap TruePeak FIR FFT & refine p18[0..11] cleanly toward 0/1,226,268 on LF lim_only TP=1!
"""
import array
import cmath
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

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
libm.tanf.argtypes = [ctypes.c_float]; libm.tanf.restype = ctypes.c_float
libm.sinf.argtypes = [ctypes.c_float]; libm.sinf.restype = ctypes.c_float
libm.cosf.argtypes = [ctypes.c_float]; libm.cosf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
inv_S  = f32(1.0 / S_safe)

# =========================================================================
# 1. SAFE DE-ESSER X-RAY (A = 3.0 & A = 5.0) -> EXACT COEFFS & REALIZATION!
# =========================================================================
print("=== 1. SAFE DE-ESSER X-RAY (A = 3.0 & A = 5.0) ===")
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 17, 20.0)]
def run_imp_de(A):
    s = array.array("f", [0.0]*(512*2))
    s[0] = f32(A); s[1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_de0)
    return [r[i*2] for i in range(32)]

y3 = run_imp_de(3.0)
y5 = run_imp_de(5.0)
y05 = run_imp_de(0.5)
b0_b = y5[0] * float(S_safe)
h_post = [b0_b] + [(b0_b / 2.0) * (y3[n] - y5[n]) for n in range(1, 16)]
det = h_post[2]*h_post[2] - h_post[1]*h_post[3]
a1_b = (-h_post[3]*h_post[2] + h_post[4]*h_post[1]) / det
a2_b = (-h_post[4]*h_post[2] + h_post[3]*h_post[3]) / det
b1_b = h_post[1] + a1_b * h_post[0]
b2_b = h_post[2] + a1_b * h_post[1] + a2_b * h_post[0]
print(f"  SAFE X-RAY BOOST COEFFS (A=3 vs A=5):")
print(f"    b0_b = {b0_b:+.10f} ({hex(f2u(f32(b0_b)))})")
print(f"    b1_b = {b1_b:+.10f} ({hex(f2u(f32(b1_b)))})")
print(f"    b2_b = {b2_b:+.10f} ({hex(f2u(f32(b2_b)))})")
print(f"    a1_b = {a1_b:+.10f} ({hex(f2u(f32(a1_b)))})")
print(f"    a2_b = {a2_b:+.10f} ({hex(f2u(f32(a2_b)))})")
for n in range(5, 9):
    print(f"    recurrence n={n}: res = {h_post[n] + a1_b*h_post[n-1] + a2_b*h_post[n-2]:+.3e}")

# Compare vs Q_pole_3pt (f64) and test on y5 (clipped) and y05 (linear)!
def qpole_3pt(f0=10000.0, Q=1.0, g=12.0, fs=48000.0):
    G = 10.0**(g/20.0); w0 = 2.0*math.pi*f0/fs; sig = w0/(2.0*Q)
    a1 = -2.0*math.exp(-sig)*math.cos(math.sqrt(w0*w0 - sig*sig))
    a2 = math.exp(-2.0*sig)
    s32 = math.sqrt(3.0)/2.0
    r1 = 1 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2
    w1 = math.pi/3.0; w2 = 2*math.pi/3.0
    d1 = w0*w0 - w1*w1; d2 = w0*w0 - w2*w2
    n1 = w0*w1*G/Q; k1 = w0*w1/Q; n2 = w0*w2*G/Q; k2 = w0*w2/Q
    h1_sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1); h2_sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2)
    s0 = 1 + a1 + a2; M0 = s0*s0; M1 = A1*h1_sq; M2 = A2*h2_sq
    B1 = M0 - 2*M1 + 2*M2; B2 = 2*M1 - (4/3)*M0 - (2/3)*M2
    sB1 = math.sqrt(B1); W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2)); b2 = W - b0
    return (b0, b1, b2, a1, a2)

qb = qpole_3pt()
print(f"  Q_pole_3pt: b0={qb[0]:+.10f}({hex(f2u(f32(qb[0])))}), b1={qb[1]:+.10f}({hex(f2u(f32(qb[1])))}), b2={qb[2]:+.10f}({hex(f2u(f32(qb[2])))}), a1={qb[3]:+.10f}({hex(f2u(f32(qb[3])))}), a2={qb[4]:+.10f}({hex(f2u(f32(qb[4])))})")

def bq_tdf2(c, x, fma=True):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        if fma:
            o = f32(float(b0)*float(xi) + float(z1))
            z1 = f32(-float(a1)*float(o) + float(f32(float(b1)*float(xi) + float(z2))))
            z2 = f32(float(b2)*float(xi) + float(f32(-a2*o)))
        else:
            o = f32(f32(b0*xi) + z1)
            z1 = f32(f32(f32(b1*xi) - f32(a1*o)) + z2)
            z2 = f32(f32(b2*xi) - f32(a2*o))
        y.append(o)
    return y

def bq_vdsp(c, x):
    ca = (ctypes.c_double * 5)(*c)
    setup = acc.vDSP_biquad_CreateSetup(ca, 1)
    delay = (ctypes.c_float * 4)()
    xa = array.array("f", x); ya = array.array("f", [0.0]*len(x))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x))
    acc.vDSP_biquad_DestroySetup(setup)
    return list(ya)

def bq_df1_f32(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    x1 = x2 = y1 = y2 = 0.0; y = []
    for xi in x:
        o = f32(float(b0)*float(xi) + float(f32(float(b1)*float(x1) + float(f32(float(b2)*float(x2) + float(f32(-float(a1)*float(y1) + float(f32(-a2*y2)))))))))
        x2 = x1; x1 = xi; y2 = y1; y1 = o
        y.append(o)
    return y

def bq_tdf2_f64(c, x):
    b0, b1, b2, a1, a2 = c
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = b0*xi + z1
        z1 = b1*xi - a1*o + z2
        z2 = b2*xi - a2*o
        y.append(f32(o))
    return y

x5_in = [5.0] + [0.0]*31
for cname, bb in [("Q_pole_3pt", qb), ("xray_5", (b0_b, b1_b, b2_b, a1_b, a2_b))]:
    b0, b1, b2, a1, a2 = bb
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    for rname, fn in [
        ("tdf2_fma", lambda c, x: bq_tdf2(c, x, True)),
        ("tdf2_no",  lambda c, x: bq_tdf2(c, x, False)),
        ("vdsp_d",   bq_vdsp),
        ("vdsp_f",   lambda c, x: bq_vdsp([float(f32(v)) for v in c], x)),
        ("tdf2_f64", bq_tdf2_f64),
    ]:
        mid = fn(bp, x5_in)
        mid_c = [f32(max(-1.0, min(1.0, f32(v * S_safe))) * inv_S) for v in mid]
        out5 = fn(bb, mid_c)
        c5 = oracle.compare_f32(array.array("f", y5), array.array("f", out5))
        print(f"  {cname:10s} {rname:8s} on A=5.0: {oracle.fmt_cmp('', c5)}")

# =========================================================================
# 2. TEST DETECTOR FILTER VARIANTS ON THE 6 INTEGER-CYCLE SINES!
# =========================================================================
print("\n=== 2. TEST DETECTOR VARIANTS ON 6 INTEGER-CYCLE SINES ===")
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# Cache the 6 sine oracle S_refs!
def make_det_secs(mode):
    secs = []
    PIf = f32(math.pi)
    for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
        if mode == "f64_bilin":
            K = math.tan(math.pi * fc / 48000.0); K2 = K*K
            for s in range(order // 2):
                c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
                d = 1.0 + c*K + K2
                b0 = (K2 if is_lp else 1.0) / d; b1 = (2.0 if is_lp else -2.0) * b0
                secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
        elif mode == "f32_bilin":
            K = libm.tanf(ctypes.c_float(f32(PIf * f32(fc) / 48000.0))); K2 = f32(K*K)
            for s in range(order // 2):
                c = f32(2.0 * libm.sinf(ctypes.c_float(f32(PIf * (2*s + 1) / (2.0 * order)))))
                d = f32(f32(1.0 + f32(c*K)) + K2)
                b0 = f32((K2 if is_lp else 1.0)/d); b1 = f32((2.0 if is_lp else -2.0)*b0)
                secs.extend([float(b0), float(b1), float(b0), float(f32(2.0*f32(K2-1.0)/d)), float(f32(f32(1.0-f32(c*K)+K2)/d))])
        elif mode == "f32_rbj":
            w0 = f32(2.0 * PIf * f32(fc) / 48000.0)
            cw = libm.cosf(ctypes.c_float(w0)); sw = libm.sinf(ctypes.c_float(w0))
            for s in range(order // 2):
                Q = f32(1.0 / f32(2.0 * libm.sinf(ctypes.c_float(f32(PIf * (2*s + 1) / (2.0 * order))))))
                al = f32(sw / f32(2.0 * Q)); a0 = f32(1.0 + al)
                b0 = f32((f32(1.0-cw) if is_lp else f32(1.0+cw))*0.5/a0)
                b1 = f32((f32(1.0-cw) if is_lp else f32(-(1.0+cw)))/a0)
                secs.extend([float(b0), float(b1), float(b0), float(f32(-2.0*cw/a0)), float(f32(f32(1.0-al)/a0))])
        elif mode == "tone3_norm":
            K = math.tan(math.pi * fc / 48000.0); K2 = K*K
            for s in range(order // 2):
                c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
                d = 1.0 + c*K + K2
                a1 = f32(2.0*(K2-1.0)/d); a2 = f32((1.0-c*K+K2)/d)
                sv = f32(1.0 + a2)
                b0 = f32((sv + a1)*0.25) if is_lp else f32((sv - a1)*0.25)
                b1 = f32(2.0*b0) if is_lp else f32(-2.0*b0)
                secs.extend([float(b0), float(b1), float(b0), float(a1), float(a2)])
    return secs

N_ss = 30720
secs_ref = make_det_secs("f64_bilin")
sine_cases = []
for kf in [53, 75, 107, 139, 171, 213]:
    f_hz = kf * 48000.0 / 512.0
    z = cmath.exp(-1j * 2 * math.pi * f_hz / 48000.0)
    Hm = 1.0 + 0j
    for s in range(3):
        b0, b1, b2, a1, a2 = secs_ref[s*5:s*5+5]
        Hm *= (b0 + b1*z + b2*z*z) / (1.0 + a1*z + a2*z*z)
    A_f = 0.5 * 0.01778 / abs(Hm)
    L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    # Find exact S_ref
    s0 = f32(pow(10.0, -2.5/20.0) * float(S_safe))
    # Compute rough S from baseline
    c_arr = (ctypes.c_double * 15)(*secs_ref)
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_s); ya = array.array("f", [0.0]*N_ss)
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_ss)
    acc.vDSP_biquad_DestroySetup(setup)
    D = 0.0; r = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
    for blk in range(N_ss // 512):
        s_i = blk * 512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
        D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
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
    sine_cases.append((f_hz, L_s, best[1]))

# Now test ALL filter variants + TDF-II f32 on these 6 pure sine cases!
for mode in ["f64_bilin", "f32_bilin", "f32_rbj", "tone3_norm"]:
    secs = make_det_secs(mode)
    c_arr = (ctypes.c_double * 15)(*secs)
    errs = []
    for f_hz, L_s, s_ref_u in sine_cases:
        setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
        delay = (ctypes.c_float * 8)()
        xa = array.array("f", L_s); ya = array.array("f", [0.0]*N_ss)
        acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_ss)
        acc.vDSP_biquad_DestroySetup(setup)
        D = 0.0; r = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
        for blk in range(N_ss // 512):
            s_i = blk * 512
            rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
            rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
            D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
        sv = f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe))
        errs.append(f2u(sv) - s_ref_u)
    print(f"  {mode:12s} (5k,7k,10k,13k,16k,20k): S_ulp_errs = {errs}")

# ALSO test what happens if we use `double` TDF-II (no vDSP_biquad!) on these 6 pure sines!
errs_d = []
for f_hz, L_s, s_ref_u in sine_cases:
    y = list(L_s)
    for s in range(3):
        b0, b1, b2, a1, a2 = secs_ref[s*5:s*5+5]
        z1 = z2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            o = b0*xi + z1; z1 = b1*xi - a1*o + z2; z2 = b2*xi - a2*o; out[i] = o
        y = out
    D = 0.0; r = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
    for blk in range(N_ss // 512):
        s_i = blk * 512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(y[i]*y[i] for i in range(s_i, s_i+512))/512.0)
        D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
    sv = f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe))
    errs_d.append(f2u(sv) - s_ref_u)
print(f"  {'f64_tdf2':12s} (5k,7k,10k,13k,16k,20k): S_ulp_errs = {errs_d}")
