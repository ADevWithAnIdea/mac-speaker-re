"""Step 60:
1) Crack the LAST 1 ULP on blk 11 of system_sounds LF sat_only os=0 -> 0/16,384 (0 ULP)!
2) Check p18_safe scaled to exact DC gain 1.0841481214 on LF lim_only TP=1 -> toward 0/1,226,268!
3) Check Q_pole 3-point matching vs stage09_rec on HF sat_only os=0 de=12 (with exact vDSP_vpoly + detector)!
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

# =========================================================================
# 1. CRACK THE LAST 1 ULP ON blk 11 OF LF sat_only os=0!
# =========================================================================
print("=== 1. CRACK LAST 1 ULP ON blk 11 OF LF sat_only os=0 ===")
S_refs = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L = list(chs_in[0][:8192]); R = list(chs_in[1][:8192])
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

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

def filt_tdf2_f32(x_arr, secs):
    y = list(x_arr)
    for b0, b1, b2, a1, a2 in secs:
        b0, b1, b2, a1, a2 = map(f32, (b0, b1, b2, a1, a2))
        z1 = 0.0; z2 = 0.0; out = []
        for xi in y:
            o = f32(float(b0)*float(xi) + float(z1))
            z1 = f32(-float(a1)*float(o) + float(f32(float(b1)*float(xi) + float(z2))))
            z2 = f32(float(b2)*float(xi) + float(f32(-a2*o)))
            out.append(o)
        y = out
    return y

def filt_3tier(x_arr, secs):
    y = list(x_arr)
    for b0, b1, b2, a1, a2 in secs:
        b0, b1, b2, a1, a2 = map(f32, (b0, b1, b2, a1, a2))
        H = [0.0]*8; z1 = 0.0; z2 = 0.0
        for i in range(8):
            xi = 1.0 if i == 0 else 0.0
            o = float(b0)*xi + z1
            z1 = float(b1)*xi - float(a1)*o + z2
            z2 = float(b2)*xi - float(a2)*o
            H[i] = f32(o)
        C1d = [1.0, -float(a1)]; C2d = [0.0, 1.0]
        for i in range(2, 8):
            C1d.append(-float(a1)*C1d[-1] - float(a2)*C1d[-2])
            C2d.append(-float(a1)*C2d[-1] - float(a2)*C2d[-2])
        C1 = [f32(v) for v in C1d]; C2 = [f32(v) for v in C2d]
        out = [0.0]*len(y); z1 = 0.0; z2 = 0.0
        for i in range(0, len(y), 8):
            xb = y[i:i+8]; yb = [0.0]*8
            for k in range(4):
                acc_v = f32(H[k]*xb[0])
                for j in range(1, k+1): acc_v = f32(float(H[k-j])*float(xb[j]) + float(acc_v))
                acc_v = f32(float(C1[k])*float(z1) + float(acc_v))
                acc_v = f32(float(C2[k])*float(z2) + float(acc_v))
                yb[k] = acc_v
            for k in range(4, 8):
                A = f32(H[k]*xb[0])
                A = f32(float(H[k-1])*float(xb[1]) + float(A))
                A = f32(float(H[k-2])*float(xb[2]) + float(A))
                A = f32(float(H[k-3])*float(xb[3]) + float(A))
                A = f32(float(C1[k])*float(z1) + float(A))
                B = f32(H[k-4]*xb[4])
                B = f32(float(C2[k])*float(z2) + float(B))
                if k >= 5: B = f32(float(H[k-5])*float(xb[5]) + float(B))
                if k >= 6: B = f32(float(H[k-6])*float(xb[6]) + float(B))
                if k >= 7: B = f32(float(H[k-7])*float(xb[7]) + float(B))
                yb[k] = f32(A + B)
            z1 = f32(-float(a1)*float(yb[7]) + float(f32(-float(a2)*float(yb[6]) + float(f32(float(b1)*float(xb[7]) + float(f32(b2*xb[6])))))))
            z2 = f32(-float(a2)*float(yb[7]) + float(f32(b2*xb[7])))
            out[i:i+8] = yb
        y = out
    return y

def svesq(arr):
    a = array.array("f", arr)
    res = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(a), 1, ctypes.byref(res), len(a))
    return res.value

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])

secs_d = butter_secs(False); secs_f = butter_secs(True)
bp_cache = {
    "vdsp_d": (filt_vdsp(L, secs_d), filt_vdsp(R, secs_d)),
    "vdsp_f": (filt_vdsp(L, secs_f), filt_vdsp(R, secs_f)),
    "tdf2":   (filt_tdf2_f32(L, secs_f), filt_tdf2_f32(R, secs_f)),
    "3tier":  (filt_3tier(L, secs_f), filt_3tier(R, secs_f)),
}

for bq_k, (bL, bR) in bp_cache.items():
    for rms_k in ["f64", "svesq"]:
        for s_k in ["pow_d_mul_f32safe", "pow_d_mul_d1e6", "pow_f_mul_f32safe", "pow_d_div_f32inv", "f32_pow_d_S"]:
            D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
            errs = []
            for blk in range(12):
                st = blk * n
                if rms_k == "f64":
                    ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
                    eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
                else:
                    ef = float(svesq(L[st:st+n])) + float(svesq(R[st:st+n]))
                    eb = float(svesq(bL[st:st+n])) + float(svesq(bR[st:st+n]))
                rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
                d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
                D = r_d * D + (1.0 - r_d) * d_blk
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                if s_k == "pow_d_mul_f32safe":
                    sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
                elif s_k == "pow_d_mul_d1e6":
                    sv = f32(pow(10.0, s_db / 20.0) * (1.0 + 1e-6))
                elif s_k == "pow_f_mul_f32safe":
                    sv = f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))) * S_safe)
                elif s_k == "pow_d_div_f32inv":
                    sv = f32(f32(pow(10.0, s_db / 20.0)) / f32(1.0 / S_safe))
                else:
                    sv = f32(f32(pow(10.0, s_db / 20.0)) * S_safe)
                if blk in S_refs:
                    errs.append(f2u(sv) - S_refs[blk])
            if all(e == 0 for e in errs) or sum(abs(e) for e in errs) <= 1:
                print(f"  bq={bq_k:6s} rms={rms_k:5s} S={s_k:18s}: blk8..11 S_ulp_errs={errs}")

# =========================================================================
# 2. CHECK SCALED p18_safe ON LF lim_only TP=1 -> TOWARD 0 ULP!
# =========================================================================
print("\n=== 2. TEST SCALED p18_safe ON LF lim_only TP=1 ===")
p18_safe = [
    -0.0089849704, +0.0161201541, -0.0288049767, +0.0515318071,
    -0.1107270898, +1.0523042015, +0.1486494738, -0.0643483987,
    +0.0359401341, -0.0212733480, +0.0118919297, +0.0018498839,
]
sc = 1.0841481214 / sum(p18_safe)
p18_sc = [v * sc for v in p18_safe]
TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370
]
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

phases = [
    array.array("f", [f32(p18_sc[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])      for m in range(12)]),
    array.array("f", [f32(p18_sc[m])      for m in range(12)]),
]
for conv_mode in ["vdsp", "scalar_fma", "scalar_nofma"]:
    pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
    for ch_arr in (L_sl, R_sl):
        pad = array.array("f", [0.0]*11 + list(ch_arr))
        for hp in phases:
            if conv_mode == "vdsp":
                out_p = array.array("f", [0.0]*M)
                prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
                for i in range(M):
                    a = abs(out_p[i])
                    if a > pk[i]: pk[i] = a
            elif conv_mode == "scalar_fma":
                for i in range(M):
                    acc_v = 0.0
                    for m in range(12): acc_v = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc_v))
                    a = abs(acc_v)
                    if a > pk[i]: pk[i] = a
            else:
                for i in range(M):
                    acc_v = 0.0
                    for m in range(12): acc_v = f32(acc_v + f32(hp[m] * pad[11 + i - m]))
                    a = abs(acc_v)
                    if a > pk[i]: pk[i] = a
    g_inst = [f32(T_eff_lf / pk[i]) if pk[i] > T_eff_lf else 1.0 for i in range(M)]
    g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
    g_in = array.array("f", [1.0]*23 + g_hold)
    g_sm = array.array("f", [0.0]*M)
    prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
    pred = array.array("f", [0.0]*(M*2))
    for blk in range(M // 512):
        st = blk * 512
        run_c = (blk < 2) or any(g_hold[st+k] < 1.0 for k in range(512)) or (blk == 3)
        for i in range(max(24, st), st + 512):
            if run_c:
                pred[i*2] = f32(L_sl[i-24] * g_sm[i])
                pred[i*2+1] = f32(R_sl[i-24] * g_sm[i])
            else:
                pred[i*2] = L_sl[i-24]
                pred[i*2+1] = R_sl[i-24]
    print(f"  TP1_p18_sc ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# =========================================================================
# 3. TEST Q_pole 3-POINT DE-ESSER ON HF sat_only os=0 de=12 (16384 frames)!
# =========================================================================
print("\n=== 3. TEST Q_pole 3-POINT DE-ESSER ON HF sat_only os=0 de=12 ===")
L_hf = list(chs_in[2][:16384]); R_hf = list(chs_in[3][:16384])
in_hf = oracle.interleave([chs_in[2][:16384], chs_in[3][:16384]])
ov_hf_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12.0)]
r_hf_de = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf_de)

def qpole_3pt(f0, Q, gain_db, fs=48000.0):
    G = 10.0**(gain_db/20.0)
    w0 = 2.0 * math.pi * f0 / fs
    sig = w0 / (2.0 * Q)
    disc = w0*w0 - sig*sig
    a1 = -2.0 * math.exp(-sig) * math.cos(math.sqrt(disc))
    a2 = math.exp(-2.0 * sig)
    s32 = math.sqrt(3.0) / 2.0
    r1 = 1.0 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1.0 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2
    w1 = math.pi / 3.0; w2 = 2.0 * math.pi / 3.0
    d1 = w0*w0 - w1*w1; d2 = w0*w0 - w2*w2
    n1 = w0*w1*G/Q; k1 = w0*w1/Q
    n2 = w0*w2*G/Q; k2 = w0*w2/Q
    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1)
    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2)
    s0 = 1.0 + a1 + a2
    M0 = s0*s0; M1 = A1*h1_sq; M2 = A2*h2_sq
    B1 = M0 - 2.0*M1 + 2.0*M2
    B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2
    sB1 = math.sqrt(B1)
    W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2)); b2 = W - b0
    return (b0, b1, b2, a1, a2)

bL_hf = filt_vdsp(L_hf, secs_d); bR_hf = filt_vdsp(R_hf, secs_d)
for label, bb in [
    ("stage09_rec", (2.5807255342, -1.5723907720, -0.1782131431, -0.4398470926, 0.2699687118)),
    ("Q_pole_3pt",  qpole_3pt(10000.0, 1.0, 12.0)),
]:
    b0, b1, b2, a1, a2 = bb
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    for bq_fn_name, bq_fn in [("vdsp", lambda x, sec: filt_vdsp(x, [sec])), ("tdf2_fma", lambda x, sec: filt_tdf2_f32(x, [sec]))]:
        pL = bq_fn(L_hf, bp); pR = bq_fn(R_hf, bp)
        D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
        oL = []; oR = []
        for blk in range(len(L_hf) // n):
            st = blk * n
            ef = sum(L_hf[i]*L_hf[i] + R_hf[i]*R_hf[i] for i in range(st, st+n))
            eb = sum(bL_hf[i]*bL_hf[i] + bR_hf[i]*bR_hf[i] for i in range(st, st+n))
            rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
            d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
            D = r_d * D + (1.0 - r_d) * d_blk
            s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
            sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
            isv = f32(1.0 / sv)
            for ch_in, ch_out in [(pL[st:st+n], oL), (pR[st:st+n], oR)]:
                u = array.array("f", [max(-cl, min(cl, f32(v * sv))) for v in ch_in])
                w = array.array("f", [0.0]*n)
                acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, n, 3)
                ch_out.extend(f32(w[i] * isv) for i in range(n))
        fL = bq_fn(oL, bb); fR = bq_fn(oR, bb)
        pred = oracle.interleave([array.array("f", fL), array.array("f", fR)])
        print(f"  {label:12s} {bq_fn_name:8s}: {oracle.fmt_cmp('', oracle.compare_f32(r_hf_de, pred))}")
