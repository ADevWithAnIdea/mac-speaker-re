"""Step 79:
1) High-SNR DeEsser hard-clip X-ray (A=3.0 & A=8.0) -> exact 32-bit hex coeffs & test 0 ULP on flavor=0!
2) High-SNR OS1_HALF hard-clip X-ray (A=1.65 vs 0.5, pair A=1.0 vs 0.5) -> check u[0..24] & flavor=0 impulse!
3) Integer-cycle sine probe of 7k/13k detector |H_det(f)| to 1e-6 dB -> find exact 1-ULP cause on LF blk 11 & HF blk 187!
4) Inspect 48-tap TruePeak FIR FFT & test multi-probe exact p18[0..11] on LF lim_only TP=1!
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

S_safe = f32(1.0 + f32(1e-6))
inv_S  = f32(1.0 / S_safe)

# =========================================================================
# 1. HIGH-SNR DE-ESSER X-RAY (A = 3.0 & A = 8.0) -> EXACT 32-BIT HEX COEFFS!
# =========================================================================
print("=== 1. HIGH-SNR DE-ESSER X-RAY (A = 3.0 & A = 8.0) ===")
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 17, 20.0)]

def run_imp_de(A):
    s = array.array("f", [0.0]*(512*2))
    s[0] = f32(A); s[1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_de0)
    return [r[i*2] for i in range(32)]

y3 = run_imp_de(3.0)
y8 = run_imp_de(8.0)
# Check y8[0] == y3[0] == b0_b / S_safe!
print(f"  y(3.0)[0] = {y3[0]:.10f} ({hex(f2u(y3[0]))}), y(8.0)[0] = {y8[0]:.10f} ({hex(f2u(y8[0]))})")
b0_b = y8[0] * float(S_safe)
# For n >= 1: y3[n] - y8[n] = (5.0 / b0_b) * h_post[n] => h_post[n] = (b0_b / 5.0) * (y3[n] - y8[n])!
h_post = [b0_b] + [(b0_b / 5.0) * (y3[n] - y8[n]) for n in range(1, 16)]
det = h_post[2]*h_post[2] - h_post[1]*h_post[3]
a1_b = (-h_post[3]*h_post[2] + h_post[4]*h_post[1]) / det
a2_b = (-h_post[4]*h_post[2] + h_post[3]*h_post[3]) / det
b1_b = h_post[1] + a1_b * h_post[0]
b2_b = h_post[2] + a1_b * h_post[1] + a2_b * h_post[0]
print(f"  EXACT DE-ESSER BOOST COEFFS (A=3 vs A=8):")
print(f"    b0_b = {b0_b:+.10f} ({hex(f2u(f32(b0_b)))})")
print(f"    b1_b = {b1_b:+.10f} ({hex(f2u(f32(b1_b)))})")
print(f"    b2_b = {b2_b:+.10f} ({hex(f2u(f32(b2_b)))})")
print(f"    a1_b = {a1_b:+.10f} ({hex(f2u(f32(a1_b)))})")
print(f"    a2_b = {a2_b:+.10f} ({hex(f2u(f32(a2_b)))})")
for n in range(5, 9):
    print(f"    recurrence n={n}: res = {h_post[n] + a1_b*h_post[n-1] + a2_b*h_post[n-2]:+.3e}")

# Compare directly with Q_pole_3pt (f64) and test BOTH on flavor=0 impulse=0.5!
y05 = run_imp_de(0.5)
def bq_tdf2_fma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = f32(float(b0)*float(xi) + float(z1))
        z1 = f32(-float(a1)*float(o) + float(f32(float(b1)*float(xi) + float(z2))))
        z2 = f32(float(b2)*float(xi) + float(f32(-a2*o)))
        y.append(o)
    return y

def bq_tdf2_nofma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        o = f32(f32(b0*xi) + z1)
        z1 = f32(f32(f32(b1*xi) - f32(a1*o)) + z2)
        z2 = f32(f32(b2*xi) - f32(a2*o))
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

def bq_df2_fma(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    w1 = w2 = 0.0; y = []
    for xi in x:
        w0 = f32(-float(a2)*float(w2) + float(f32(-float(a1)*float(w1) + float(xi))))
        o  = f32(float(b2)*float(w2) + float(f32(float(b1)*float(w1) + float(f32(b0*w0)))))
        w2 = w1; w1 = w0
        y.append(o)
    return y

# Also extract EXACT de_pre[0..8] by putting a clip at n=1, or checking y(8.0) directly!
# Wait: for y(8.0):
#   x_pre[0] = 8.0 * b0_p -> clips to 1.0 (after * S_safe)
#   x_pre[n] (n>=1) is NOT clipped -> gets multiplied by S_safe then inv_S -> enters de_post!
#   Compare pred_8 = de_post(inv_S * clamp(S_safe * de_pre(8.0*delta), -1, 1)) vs y8!
x8_in = [8.0] + [0.0]*31
bp = (1.0/b0_b, a1_b/b0_b, a2_b/b0_b, b1_b/b0_b, b2_b/b0_b)
bb = (b0_b, b1_b, b2_b, a1_b, a2_b)
for rname, fn in [("tdf2_fma", bq_tdf2_fma), ("tdf2_no", bq_tdf2_nofma), ("df1_fma", bq_df1_fma), ("df2_fma", bq_df2_fma)]:
    mid = fn(bp, x8_in)
    mid_c = [f32(max(-1.0, min(1.0, f32(v * S_safe))) * inv_S) for v in mid]
    out8 = fn(bb, mid_c)
    c8 = oracle.compare_f32(array.array("f", y8), array.array("f", out8))
    print(f"  X-ray coeffs on A=8.0 clipped ({rname:8s}): {oracle.fmt_cmp('', c8)}")

# Also check on A=0.5 unclipped!
x05_in = [0.5] + [0.0]*31
for rname, fn in [("tdf2_fma", bq_tdf2_fma), ("tdf2_no", bq_tdf2_nofma), ("df1_fma", bq_df1_fma), ("df2_fma", bq_df2_fma)]:
    mid = fn(bp, x05_in)
    mid_c = [f32(f32(v * S_safe) * inv_S) for v in mid]
    out05 = fn(bb, mid_c)
    c05 = oracle.compare_f32(array.array("f", y05), array.array("f", out05))
    print(f"  X-ray coeffs on A=0.5 linear  ({rname:8s}): max_abs={c05['max_abs']:.3e}, f1..4={[round(v*1e9,3) for v in out05[1:5]]} (ref={[round(v*1e9,3) for v in y05[1:5]]})")

# =========================================================================
# 2. HIGH-SNR OS1_HALF X-RAY (A=1.65 vs 0.5, pair A=1.0 vs 0.5)!
# =========================================================================
print("\n=== 2. HIGH-SNR OS1_HALF X-RAY ===")
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
          ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
def run_os(imp_pairs):
    s = array.array("f", [0.0]*(512*2))
    for t, A in imp_pairs:
        s[t*2] = f32(A); s[t*2+1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_os0)
    return [r[i*2] for i in range(64, 113)]

# Even taps: A=1.65 (2*1.65*0.375 = 1.2375 -> clips ONLY k=0 by Delta=0.2375; 2*1.65*0.29165 = 0.9624 < 1.0!)
# Linear reference: A=0.5 -> 3.3 * y(0.5) - y(1.65) = (2*1.65*u[0] - 1/S_safe) * u[2*m]!
# Solve u[0] from m=0: D0 = 3.3*y(0.5)[24] - y(1.65)[24] = (3.3*u[0] - inv_S) * u[0] -> quadratic for u[0]!!
y_e0 = run_os([(64, 0.5)])
y_e1 = run_os([(64, 1.65)])
D_ev = [3.3 * y_e0[i] - y_e1[i] for i in range(49)]
# Solve 3.3*u0^2 - inv_S*u0 - D_ev[24] = 0
u0_ex = (float(inv_S) + math.sqrt(float(inv_S)**2 + 4.0 * 3.3 * D_ev[24])) / (2.0 * 3.3)
Delta_ev = 3.3 * u0_ex - float(inv_S)
u_ex = [0.0]*25
u_ex[0] = u0_ex
for m in range(1, 13):
    u_ex[2*m] = 0.5 * (D_ev[24 + m] + D_ev[24 - m]) / Delta_ev

# Odd taps: pair (64: A, 65: A) with A=1.0 (clips ONLY k=+1 by 4*u[1] - inv_S = 0.1666) vs A=0.5 (linear)!
y_o0 = run_os([(64, 0.5), (65, 0.5)])
y_o1 = run_os([(64, 1.0), (65, 1.0)])
D_od = [2.0 * y_o0[i] - y_o1[i] for i in range(49)]
# Solve 4.0*u1^2 - inv_S*u1 - 0.5*(D_od[24]+D_od[25]) = 0
D_od1 = 0.5 * (D_od[24] + D_od[25])
u1_ex = (float(inv_S) + math.sqrt(float(inv_S)**2 + 4.0 * 4.0 * D_od1)) / (2.0 * 4.0)
Delta_od = 4.0 * u1_ex - float(inv_S)
u_ex[1] = u1_ex
for m in range(1, 12):
    u_ex[2*m + 1] = 0.5 * (D_od[24 - m] + D_od[25 + m]) / Delta_od

print(f"  High-SNR OS1_HALF DC sum = {u_ex[0] + 2*sum(u_ex[1:]):.10f}")
print(f"    u[0]={u_ex[0]:+.10f}, u[1]={u_ex[1]:+.10f}, u[8]={u_ex[8]:+.10e}, u[16]={u_ex[16]:+.10e}, u[24]={u_ex[24]:+.10e}")
filt = array.array("f", [f32(u_ex[abs(i - 24)]) for i in range(49)])
os_in = array.array("f", [0.0]*(48 + 1024))
os_in[48 + 2*64] = f32(2.0 * f32(0.5 * S_safe))
os_mid = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
os_mid2 = array.array("f", [0.0]*48 + list(os_mid))
os_out = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
pred_05 = [f32(os_out[2*i] * inv_S) for i in range(64, 113)]
print(f"  High-SNR X-ray OS1_HALF on flavor=0 impulse=0.5: {oracle.fmt_cmp('', oracle.compare_f32(array.array('f', y_e0), array.array('f', pred_05)))}")

# =========================================================================
# 3. INTEGER-CYCLE SINE PROBE OF 7k/13k DETECTOR |H_det(f)| TO 1e-6 dB!
# =========================================================================
print("\n=== 3. INTEGER-CYCLE SINE PROBE OF 7k/13k DETECTOR (f = k * 93.75 Hz) ===")
# Mix k0 = 5 (468.75 Hz, amp 0.5) + k_f (amp A_f so D_ss ≈ -35 dB)!
# Run 40960 frames (80 blocks of 512 -> steady state to 1e-5 dB!), compare exact sample-by-sample SIM vs ORACLE!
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

c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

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

def sim_last_S(L_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_arr); ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    D = 0.0; r = float(libm.expf(ctypes.c_float(-512.0/4800.0)))
    for blk in range(len(L_arr) // 512):
        st = blk * 512
        ef = sum(L_arr[i]*L_arr[i] for i in range(st, st+512))
        eb = sum(ya[i]*ya[i] for i in range(st, st+512))
        rf = math.sqrt(ef / 512.0); rb = math.sqrt(eb / 512.0)
        D = r * D + (1.0 - r) * (20.0 * math.log10(rb / (rf + 1e-6) + 1e-6))
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    return D, f32(pow(10.0, s_db / 20.0) * float(S_safe))

N_ss = 30720 # 60 blocks of 512
for kf in [53, 75, 107, 139, 171, 213]: # ~5k, 7k, 10k, 13k, 16k, 20k Hz
    f_hz = kf * 48000.0 / 512.0
    # Compute |H| roughly to pick A_f for D ≈ -35 dB
    z = cmath.exp(-1j * 2 * math.pi * f_hz / 48000.0)
    Hm = 1.0 + 0j
    for s in range(3):
        b0, b1, b2, a1, a2 = secs[s*5:s*5+5]
        Hm *= (b0 + b1*z + b2*z*z) / (1.0 + a1*z + a2*z*z)
    A_f = 0.5 * 0.01778 / abs(Hm)
    L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
    D_sim, S_sim = sim_last_S(L_s)
    # Find exact S_ref on last block!
    st = N_ss - 512
    sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    u0 = f2u(S_sim); best = (9999, u0)
    for ds in range(-32, 33):
        sv = u2f(u0 + ds); isv = f32(1.0 / sv)
        u = array.array("f", [max(-cl, min(cl, f32(x * sv))) for x in sub_in])
        w = array.array("f", [0.0]*1024)
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
        p = array.array("f", [f32(w[i] * isv) for i in range(1024)])
        dc = oracle.compare_f32(sub_r, p)["diffs"]
        if dc < best[0]: best = (dc, u0 + ds)
    D_ref = 2.0 * (20.0 * math.log10(u2f(best[1]) / float(S_safe))) - 30.0
    print(f"  f={f_hz:8.2f} Hz: best_diffs={best[0]:2d}/1024, S_ulp_err={u0-best[1]:+3d}, D_err={D_sim-D_ref:+.7f} dB")
