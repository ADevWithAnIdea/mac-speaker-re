"""Step 61:
1) Pin the LAST 1 ULP on blk 11 of LF sat_only os=0 (check exact double D/S/r_blk/exp10/vDSP_rmsqv)!
2) Diagnose the exact pk_ref[i] - pk_pred[i] on LF lim_only TP=1 (i=1164..1204, 1258..1293) and
   check why p18_sc differed from stage09_K!
3) Test Tone3-style hybrid f32-poles + f64-solve Q_pole_3pt & DF-I/DF-II/TDF-II on DeEsser!
"""
import array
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
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.__exp10.argtypes = [ctypes.c_double]; libm.__exp10.restype = ctypes.c_double
libm.__exp10f.argtypes = [ctypes.c_float]; libm.__exp10f.restype = ctypes.c_float

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)

# =========================================================================
# 1. PIN THE LAST 1 ULP ON blk 11 OF LF sat_only os=0!
# =========================================================================
print("=== 1. PIN LAST 1 ULP ON blk 11 OF LF sat_only os=0 ===")
S_refs = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
L = list(chs_in[0][:6144]); R = list(chs_in[1][:6144])

def butter_secs(cast_f32=False):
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
            sec = (b0, b1, b0, a1, a2)
            if cast_f32: sec = tuple(float(f32(v)) for v in sec)
            secs.append(sec)
    return secs

def filt_vdsp(x_arr, secs):
    c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
    setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
    delay = (ctypes.c_float * (2 * len(secs) + 2))()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return list(ya)

bL = filt_vdsp(L, butter_secs(False)); bR = filt_vdsp(R, butter_secs(False))
S_safe = f32(1.0 + f32(1e-6))

# Print exact double S on blk 8..11 vs exact S_ref midpoint!
D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
for blk in range(12):
    st = blk * n
    ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
    eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
    rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
    d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
    D = r_d * D + (1.0 - r_d) * d_blk
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    S_d = pow(10.0, s_db / 20.0) * float(S_safe)
    if blk in S_refs:
        sr = u2f(S_refs[blk])
        ulp = u2f(S_refs[blk] + 1) - sr
        print(f"  blk {blk:2d}: S_d={S_d:.12f}, S_ref={sr:.12f}, (S_d - S_ref)/ulp = {(S_d - sr)/ulp:+.4f} ULP")

# Test r_blk variants & d_blk/D precision variants!
print("  Testing r_blk & D/S precision variants:")
for label, r_val, f32_dblk, f32_D, s_formula in [
    ("r=exp(-n/4800) f64",           math.exp(-512/4800.0), False, False, "mul_safe"),
    ("r=expf(-n/4800) f64_D",        float(libm.expf(ctypes.c_float(-512/4800.0))), False, False, "mul_safe"),
    ("r=exp(-1/4800)**512",          math.exp(-1/4800.0)**512, False, False, "mul_safe"),
    ("r=expf(-1/4800)**512",         float(libm.expf(ctypes.c_float(-1/4800.0)))**512, False, False, "mul_safe"),
    ("r=exp(-n/4800) f32_dblk",      math.exp(-512/4800.0), True,  False, "mul_safe"),
    ("r=exp(-n/4800) f64_D + exp10", math.exp(-512/4800.0), False, False, "exp10"),
    ("r=exp(-n/4800) f64_D + 1e-6add",math.exp(-512/4800.0), False, False, "add_1e6_scaled"),
    ("r=exp(-n/4800) S_d/(1-1e-6)",  math.exp(-512/4800.0), False, False, "div_1m1e6"),
    ("r=exp(-n/4800) (S_raw+0.5e-6)",math.exp(-512/4800.0), False, False, "pow_f32"),
    ("r=exp(-n/4800) f32_D",         math.exp(-512/4800.0), False, True,  "mul_safe"),
    ("r=1-exp_m1",                   1.0 - float(f32(1.0 - math.exp(-512/4800.0))), False, False, "mul_safe"),
]:
    D = 0.0; errs = []
    for blk in range(12):
        st = blk * n
        ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
        eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
        rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
        if f32_dblk:
            d_blk = float(f32(20.0 * libm.log10f(ctypes.c_float(f32(f32(rb / f32(rf + f32(1e-6))) + f32(1e-6))))))
        else:
            d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
        D = r_val * D + (1.0 - r_val) * d_blk
        if f32_D: D = float(f32(D))
        s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
        if s_formula == "mul_safe":
            sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
        elif s_formula == "exp10":
            sv = f32(libm.__exp10(ctypes.c_double(s_db / 20.0)) * float(S_safe))
        elif s_formula == "add_1e6_scaled":
            sv = f32(pow(10.0, s_db / 20.0) * (1.0 + 1e-6))
        elif s_formula == "div_1m1e6":
            sv = f32(pow(10.0, s_db / 20.0) / (1.0 - 1e-6))
        else:
            sv = f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)
        if blk in S_refs:
            errs.append(f2u(sv) - S_refs[blk])
    print(f"    {label:32s}: blk8..11 errs={errs}")

# =========================================================================
# 2. DIAGNOSE EXACT pk_ref ON LF lim_only TP=1!
# =========================================================================
print("\n=== 2. DIAGNOSE EXACT pk_ref ON LF lim_only TP=1 ===")
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# Reconstruct EXACT g_sm_ref at the two flat plateaus!
# Plateau 1: i = 1186 is held for 74 frames [1186..1259], after 24-tap half-sine conv it is COMPLETELY FLAT on [1209..1259]!
# Plateau 2: i = 1269 is held for 74 frames [1269..1342], after 24-tap half-sine conv it is COMPLETELY FLAT on [1292..1342]!
T_eff_lf = u2f(0x3f353bd4)
for pname, i_peak, f_lo, f_hi in [("Plateau1 (i=1186, R_7/8)", 1186, 1212, 1245), ("Plateau2 (i=1269, L_7/8)", 1269, 1295, 1328)]:
    gs = []
    for i in range(f_lo, f_hi):
        if abs(L_sl[i-24]) > 0.1: gs.append(r1[i*2] / L_sl[i-24])
        if abs(R_sl[i-24]) > 0.1: gs.append(r1[i*2+1] / R_sl[i-24])
    g_ref_min = min(gs)
    pk_ref = T_eff_lf / g_ref_min
    # Compare with stage09_K and p18_sc!
    TP_P18_K = [
        -0.008985670,  0.016119213, -0.028807542,  0.051531776,
        -0.110726929,  1.052306354,  0.148650848, -0.064349244,
         0.035942587, -0.021273564,  0.011892073,  0.001848270
    ]
    p18_safe = [
        -0.0089849704, +0.0161201541, -0.0288049767, +0.0515318071,
        -0.1107270898, +1.0523042015, +0.1486494738, -0.0643483987,
        +0.0359401341, -0.0212733480, +0.0118919297, +0.0018498839,
    ]
    sc = 1.0841481214 / sum(p18_safe)
    p18_sc = [v * sc for v in p18_safe]
    ch = R_sl if "R_7/8" in pname else L_sl
    pk_k  = abs(sum(f32(TP_P18_K[m]) * ch[i_peak - m] for m in range(12)))
    pk_sc = abs(sum(f32(p18_sc[m])   * ch[i_peak - m] for m in range(12)))
    pk_sf = abs(sum(f32(p18_safe[m]) * ch[i_peak - m] for m in range(12)))
    print(f"  {pname}: g_ref={g_ref_min:.9f} -> pk_ref={pk_ref:.9f}")
    print(f"    stage09_K: pk={pk_k:.9f}  (err={pk_k-pk_ref:+.3e}, g_ulp={f2u(f32(T_eff_lf/pk_k))-f2u(f32(g_ref_min)):+d})")
    print(f"    p18_sc   : pk={pk_sc:.9f}  (err={pk_sc-pk_ref:+.3e}, g_ulp={f2u(f32(T_eff_lf/pk_sc))-f2u(f32(g_ref_min)):+d})")
    print(f"    p18_safe : pk={pk_sf:.9f}  (err={pk_sf-pk_ref:+.3e}, g_ulp={f2u(f32(T_eff_lf/pk_sf))-f2u(f32(g_ref_min)):+d})")
    # Also check the 12 input samples ch[i_peak - 11 .. i_peak] to see how flat/curvy the signal is!
    print(f"    x[i_peak-11..i_peak] = {[round(ch[i_peak-11+j], 4) for j in range(12)]}")

# =========================================================================
# 3. TEST TONE3-STYLE HYBRID f32-POLES + f64-SOLVE Q_pole_3pt ON DE-ESSER!
# =========================================================================
print("\n=== 3. TEST TONE3-STYLE HYBRID Q_pole_3pt ON DE-ESSER ===")
imp = array.array("f", [0.0]*(512*2))
imp[0] = 0.5; imp[1] = 0.5
ov_de_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0)]
ref_de0 = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_de_f0)

def qpole_tone3_hybrid(f0, Q, gain_db, fs=48000.0):
    G = libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(gain_db / 20.0)))
    w0 = f32(f32(2.0 * f32(math.pi) * f32(f0)) / f32(fs))
    sig = f32(w0 / f32(2.0 * f32(Q)))
    disc = f32(f32(w0*w0) - f32(sig*sig))
    a1 = f32(-2.0 * libm.expf(ctypes.c_float(-sig)) * f32(math.cos(f32(math.sqrt(disc)))))
    a2 = libm.expf(ctypes.c_float(f32(-2.0 * sig)))
    s32 = f32(0.8660254037844386)
    r1 = f32(f32(1.0 + f32(0.5*a1)) - f32(0.5*a2)); i1 = f32(s32 * f32(a1 + a2))
    r2 = f32(f32(1.0 - f32(0.5*a1)) - f32(0.5*a2)); i2 = f32(s32 * f32(a1 - a2))
    A1f = f32(f32(r1*r1) + f32(i1*i1))
    A2f = f32(f32(r2*r2) + f32(i2*i2))
    w1 = f32(f32(math.pi) / 3.0); w2 = f32(2.0 * f32(math.pi) / 3.0)
    d1 = f32(f32(w0*w0) - f32(w1*w1)); d2 = f32(f32(w0*w0) - f32(w2*w2))
    n1 = f32(f32(w0*w1*G) / f32(Q)); k1 = f32(f32(w0*w1) / f32(Q))
    n2 = f32(f32(w0*w2*G) / f32(Q)); k2 = f32(f32(w0*w2) / f32(Q))
    h1 = f32(math.sqrt(f32(f32(f32(d1*d1)+f32(n1*n1)) / f32(f32(d1*d1)+f32(k1*k1)))))
    h2 = f32(math.sqrt(f32(f32(f32(d2*d2)+f32(n2*n2)) / f32(f32(d2*d2)+f32(k2*k2)))))
    s0d = 1.0 + float(a1) + float(a2)
    M0d = s0d * s0d
    M1d = float(A1f) * (float(h1) * float(h1))
    M2d = float(A2f) * (float(h2) * float(h2))
    B1d = M0d - 2.0*M1d + 2.0*M2d
    B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d
    sB1d = math.sqrt(B1d)
    Wd = 0.5*(s0d + sB1d); b1d = 0.5*(s0d - sB1d)
    b0d = 0.5*(Wd + math.sqrt(Wd*Wd + B2d)); b2d = Wd - b0d
    return (b0d, b1d, b2d, float(a1), float(a2))

def bq_tdf2_fma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = f32(float(b0)*float(xi) + float(z1))
        z1 = f32(-float(a1)*float(o) + float(f32(float(b1)*float(xi) + float(z2))))
        z2 = f32(float(b2)*float(xi) + float(f32(-a2*o)))
        y.append(o)
    return y

def bq_df2_fma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    w1 = 0.0; w2 = 0.0; y = []
    for xi in x:
        w0 = f32(-float(a2)*float(w2) + float(f32(-float(a1)*float(w1) + float(xi))))
        o  = f32(float(b2)*float(w2) + float(f32(float(b1)*float(w1) + float(f32(b0*w0)))))
        w2 = w1; w1 = w0
        y.append(o)
    return y

def bq_df1_fma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    x1 = x2 = y1 = y2 = 0.0; y = []
    for xi in x:
        o = f32(-float(a2)*float(y2) + float(f32(-float(a1)*float(y1) + float(f32(float(b2)*float(x2) + float(f32(float(b1)*float(x1) + float(f32(b0*xi)))))))))
        x2 = x1; x1 = xi; y2 = y1; y1 = o
        y.append(o)
    return y

bb = qpole_tone3_hybrid(10000.0, 1.0, 12.0)
b0, b1, b2, a1, a2 = bb
bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
x_in = [0.5] + [0.0]*15
print("  Oracle f0..6: " + ", ".join(f"{ref_de0[i*2]:+.3e}" for i in range(7)))
for rname, fn in [("tdf2_fma", bq_tdf2_fma), ("df2_fma", bq_df2_fma), ("df1_fma", bq_df1_fma)]:
    out = fn(bb, fn(bp, x_in))
    d = sum(1 for i in range(16) if f2u(out[i]) != f2u(ref_de0[i*2]))
    print(f"  hybrid {rname:8s} (diffs={d:2d}/16) f0..6: " + ", ".join(f"{out[i]:+.3e}" for i in range(7)))
