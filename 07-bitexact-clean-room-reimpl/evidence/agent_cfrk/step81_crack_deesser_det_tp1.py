"""Step 81:
1) Test DeEsser with double-precision TDF-II + float32 coeffs (Q_pole_3pt vs xray_5) on y(0.5), y(5.0),
   AND on HF sat_only os=0 de=12 (16384 frames)!
2) Test detector Q-rounding / PI-rounding / exact fit of (fc_hp, Q1, Q2, fc_lp, Q_lp) on the 6 integer-cycle sines!
3) Inspect 48-tap TruePeak FIR h[0..47] spectrum + test 48-tap 4x zero-stuffed vDSP_conv & double dot product on LF lim_only TP=1!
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

S_safe = f32(1.0 + f32(1e-6))
inv_S  = f32(1.0 / S_safe)
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)

# =========================================================================
# 1. DE-ESSER: TEST DOUBLE-STATE + FLOAT32 COEFFS ON y(0.5), y(5.0), & HF de=12!
# =========================================================================
print("=== 1. DE-ESSER: DOUBLE-STATE + FLOAT32 COEFFS ON y(0.5), y(5.0), HF de=12 ===")
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 17, 20.0)]
def run_imp_de(A):
    s = array.array("f", [0.0]*(512*2)); s[0] = f32(A); s[1] = f32(A)
    return [oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_de0)[i*2] for i in range(32)]

y05 = run_imp_de(0.5)
y5  = run_imp_de(5.0)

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

def bq_tdf2_d_f32c(c, x):
    """Double state, float32-quantized coefficients."""
    b0, b1, b2, a1, a2 = [float(f32(v)) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = b0*xi + z1; z1 = b1*xi - a1*o + z2; z2 = b2*xi - a2*o
        y.append(f32(o))
    return y

def bq_tdf2_d_f64c(c, x):
    """Double state, double coefficients."""
    b0, b1, b2, a1, a2 = c
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = b0*xi + z1; z1 = b1*xi - a1*o + z2; z2 = b2*xi - a2*o
        y.append(f32(o))
    return y

qb = qpole_3pt()
xb = (2.5800102520, -1.5723586159, -0.1776235554, -0.4400624023, 0.2700909011)
for cname, bb in [("Q_pole_3pt", qb), ("xray_5", xb)]:
    b0, b1, b2, a1, a2 = bb
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    for rname, fn in [("d_f32c", bq_tdf2_d_f32c), ("d_f64c", bq_tdf2_d_f64c)]:
        m05 = [f32(f32(v * S_safe) * inv_S) for v in fn(bp, [0.5]+[0.0]*31)]
        o05 = fn(bb, m05)
        m5  = [f32(max(-1.0, min(1.0, f32(v * S_safe))) * inv_S) for v in fn(bp, [5.0]+[0.0]*31)]
        o5  = fn(bb, m5)
        print(f"  {cname:10s} {rname}: y05 f1..4={[round(v*1e9,3) for v in o05[1:5]]} (ref={[round(v*1e9,3) for v in y05[1:5]]}) | y5 SNR={oracle.compare_f32(array.array('f',y5), array.array('f',o5))['snr_db']:.2f} dB")

# Test on HF sat_only os=0 de=12 (16384 frames)!
L_hf = list(chs_in[2][:16384]); R_hf = list(chs_in[3][:16384])
in_hf = oracle.interleave([chs_in[2][:16384], chs_in[3][:16384]])
ov_hf_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12.0)]
r_hf_de = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf_de)
ov_hf_de_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0)]
r_hf_de_f0 = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf_de_f0)

# First check flavor=0 on real audio (pure de_post(inv_S * S_safe * de_pre(x)), zero cubic!)
for cname, bb in [("Q_pole_3pt", qb), ("xray_5", xb)]:
    b0, b1, b2, a1, a2 = bb
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    for rname, fn in [("d_f64c", bq_tdf2_d_f64c), ("d_f32c", bq_tdf2_d_f32c)]:
        pL = [f32(f32(v * S_safe) * inv_S) for v in fn(bp, L_hf)]
        pR = [f32(f32(v * S_safe) * inv_S) for v in fn(bp, R_hf)]
        oL = fn(bb, pL); oR = fn(bb, pR)
        pred = oracle.interleave([array.array("f", oL), array.array("f", oR)])
        print(f"  HF flavor=0 de=12 {cname:10s} {rname}: {oracle.fmt_cmp('', oracle.compare_f32(r_hf_de_f0, pred))}")

# Also test Q_pole_3pt with d_f64c on flavor=1 HF de=12!
secs_det = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs_det.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_det = (ctypes.c_double * 15)(*secs_det)
def filt_det(x):
    setup = acc.vDSP_biquad_CreateSetup(c_det, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", x); ya = array.array("f", [0.0]*len(x))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya
bL_hf = filt_det(L_hf); bR_hf = filt_det(R_hf)

for cname, bb in [("Q_pole_3pt", qb), ("xray_5", xb)]:
    b0, b1, b2, a1, a2 = bb
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    for rname, fn in [("d_f64c", bq_tdf2_d_f64c), ("d_f32c", bq_tdf2_d_f32c)]:
        pL = fn(bp, L_hf); pR = fn(bp, R_hf)
        D = 0.0; r = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
        oL = []; oR = []
        for blk in range(16384 // 512):
            st = blk * 512
            rf = math.sqrt(sum(L_hf[i]*L_hf[i]+R_hf[i]*R_hf[i] for i in range(st,st+512))/1024.0)
            rb = math.sqrt(sum(bL_hf[i]*bL_hf[i]+bR_hf[i]*bR_hf[i] for i in range(st,st+512))/1024.0)
            D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
            s_db = max(-5.0, min(0.0, 0.5*(D+30.0)))
            sv = f32(pow(10.0, s_db/20.0)*float(S_safe)); isv = f32(1.0/sv)
            for ch_i, ch_o in [(pL[st:st+512], oL), (pR[st:st+512], oR)]:
                u = array.array("f", [max(-cl, min(cl, f32(v*sv))) for v in ch_i])
                w = array.array("f", [0.0]*512)
                acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 512, 3)
                ch_o.extend(f32(w[i]*isv) for i in range(512))
        fL = fn(bb, oL); fR = fn(bb, oR)
        pred = oracle.interleave([array.array("f", fL), array.array("f", fR)])
        print(f"  HF flavor=1 de=12 {cname:10s} {rname}: {oracle.fmt_cmp('', oracle.compare_f32(r_hf_de, pred))}")

# =========================================================================
# 2. INSPECT 48-TAP TRUE-PEAK FIR SPECTRUM & TEST 48-TAP ZERO-STUFFED vDSP_conv!
# =========================================================================
print("\n=== 2. INSPECT 48-TAP TRUE-PEAK FIR SPECTRUM & 48-TAP ZERO-STUFFED vDSP_conv ===")
p18_fix = [
    -0.008985052,  0.016120173, -0.028804940,  0.051531751,
    -0.110726977,  1.052304268,  0.148649097, -0.064348511,
     0.035940055, -0.021273397,  0.011891911,  0.001849819,
]
p38 = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370,
]
# Interleave into full 48-tap symmetric FIR h[0..47]!
# Wait: phase 7/8 is p18[m], phase 5/8 is p38[m], phase 3/8 is p38[11-m], phase 1/8 is p18[11-m]!
# Check symmetry: h[4*m + 0] = p18[11-m], h[4*m + 1] = p38[11-m], h[4*m + 2] = p38[m], h[4*m + 3] = p18[m]!
# Check h[47 - (4*m + 0)] = h[4*(11-m) + 3] = p18[11-m] == h[4*m + 0]! SYMMETRIC!!
h48 = [0.0]*48
for m in range(12):
    h48[4*m + 0] = p18_fix[11 - m]
    h48[4*m + 1] = p38[11 - m]
    h48[4*m + 2] = p38[m]
    h48[4*m + 3] = p18_fix[m]
print("  48-tap FIR h[0..23] (first half; h[47-n] = h[n]):")
for i in range(0, 24, 4):
    print(f"    h[{i:2d}..{i+3:2d}] = {[round(v, 7) for v in h48[i:i+4]]}")
# Check |H(w)| at f_4x = 0, 12k, 18k, 20k, 22k, 24k (fs/2), 26k, 30k, 48k, 72k, 96k (out of 192 kHz = 4*48 kHz)!
print("  48-tap FIR frequency response |H(f)| (fs_4x = 192 kHz, divided by 4):")
for f in [0, 5000, 10000, 15000, 18000, 20000, 22000, 24000, 26000, 30000, 48000, 72000, 96000]:
    w = 2 * math.pi * f / 192000.0
    H = sum(h48[n] * cmath.exp(-1j * w * n) for n in range(48)) / 4.0
    print(f"    f={f:6d} Hz: |H|={abs(H):.7f} ({20*math.log10(max(abs(H),1e-12)):+7.2f} dB)")

# Test 48-tap 4x zero-stuffed vDSP_conv AND double-precision dot product on LF lim_only TP=1 active slice!
c0_i, c1_i = 95232, 97792
L_sl = chs_in[0][c0_i:c1_i]; R_sl = chs_in[1][c0_i:c1_i]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

# Mode A: 48-tap 4x zero-stuffed vDSP_conv!
h48_arr = array.array("f", [f32(v) for v in h48])
pk_48 = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
for ch_arr in (L_sl, R_sl):
    # Zero-stuff 4x: pad 47 zeros before!
    z4 = array.array("f", [0.0]*(47 + 4*M))
    for i in range(M): z4[47 + 4*i] = ch_arr[i]
    out4 = array.array("f", [0.0]*(4*M))
    prim.mac_conv_vdsp(as_f32_ptr(z4), len(z4), as_f32_ptr(h48_arr), 48, as_f32_ptr(out4), 4*M)
    for i in range(M):
        for p in range(4):
            a = abs(out4[4*i + p])
            if a > pk_48[i]: pk_48[i] = a

# Mode B: double-precision 12-tap dot product!
pk_64 = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
phases_d = [
    [p18_fix[11 - m] for m in range(12)],
    [p38[11 - m]     for m in range(12)],
    [p38[m]          for m in range(12)],
    [p18_fix[m]      for m in range(12)],
]
for ch_arr in (L_sl, R_sl):
    pad = [0.0]*11 + [float(v) for v in ch_arr]
    for hp in phases_d:
        for i in range(M):
            acc_v = sum(hp[m] * pad[11 + i - m] for m in range(12))
            a = f32(abs(acc_v))
            if a > pk_64[i]: pk_64[i] = a

for tag, pk in [("48tap_4x_vdsp", pk_48), ("f64_dot", pk_64)]:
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
                pred[i*2] = f32(L_sl[i-24] * g_sm[i]); pred[i*2+1] = f32(R_sl[i-24] * g_sm[i])
            else:
                pred[i*2] = L_sl[i-24]; pred[i*2+1] = R_sl[i-24]
    print(f"  TP1 {tag:14s}: {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")
