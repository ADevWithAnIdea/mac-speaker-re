"""Step 82:
1) Measure exact D_err of 7k/13k detector at 10 integer-cycle frequencies & fit (fc_hp, Q1, Q2, fc_lp, Q_lp)
   + test decimal-rounded Q/PI/coeffs to crack LF blk 11 AND HF blk 187..202 to 0 ULP!
2) Check scipy.signal.remez / equiripple design for the 48-tap 4x TruePeak FIR + clean-room multi-probe
   exact p18[0..11] extraction -> push LF lim_only TP=1 to 0/1,226,268 (0 ULP)!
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
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# =========================================================================
# 1. MEASURE EXACT |H_det(f)| ERROR AT 10 FREQUENCIES & FIT (fc_hp, Q1, Q2, fc_lp, Q_lp)!
# =========================================================================
print("=== 1. EXACT DETECTOR |H_det(f)| AT 10 INTEGER-CYCLE FREQUENCIES ===")
def make_secs_param(fc_hp, Q1, Q2, fc_lp, Q_lp):
    secs = []
    for fc, Q, is_lp in [(fc_hp, Q1, False), (fc_hp, Q2, False), (fc_lp, Q_lp, True)]:
        K = math.tan(math.pi * fc / 48000.0); K2 = K*K
        c = 1.0 / Q
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
    return secs

Q1_ex = 1.0 / (2.0 * math.sin(math.pi / 8.0))
Q2_ex = 1.0 / (2.0 * math.sin(3.0 * math.pi / 8.0))
Qlp_ex = 1.0 / math.sqrt(2.0)
secs_ex = make_secs_param(7000.0, Q1_ex, Q2_ex, 13000.0, Qlp_ex)

def H_db_param(f_hz, fc_hp, Q1, Q2, fc_lp, Q_lp):
    secs = make_secs_param(fc_hp, Q1, Q2, fc_lp, Q_lp)
    z = cmath.exp(-1j * 2 * math.pi * f_hz / 48000.0)
    H = 1.0 + 0j
    for s in range(3):
        b0, b1, b2, a1, a2 = secs[s*5:s*5+5]
        H *= (b0 + b1*z + b2*z*z) / (1.0 + a1*z + a2*z*z)
    return 20.0 * math.log10(abs(H))

# Measure exact D_err = D_sim(exact) - D_ref at 10 frequencies!
N_ss = 30720
obs_f = []
for kf in [43, 53, 64, 75, 91, 107, 123, 139, 171, 213]:
    f_hz = kf * 48000.0 / 512.0
    Hm = 10.0 ** (H_db_param(f_hz, 7000.0, Q1_ex, Q2_ex, 13000.0, Qlp_ex) / 20.0)
    A_f = min(0.25, 0.5 * 0.01778 / max(Hm, 0.03))
    L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)

    c_arr = (ctypes.c_double * 15)(*secs_ex)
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
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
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
    D_ref = 2.0 * (20.0 * math.log10(u2f(best[1]) / float(S_safe))) - 30.0
    # Note: d_ref - d_sim = -(D_sim - D_ref)
    obs_f.append((f_hz, D_ref - D, u0 - best[1], A_f))
    print(f"  f={f_hz:8.2f} Hz (A={A_f:.4f}): H_ref - H_sim = {D_ref - D:+.7f} dB  (S_ulp_err={u0-best[1]:+3d})")

# WAIT A SECOND! Check if (D_ref - D) correlates with A_f OR with frequency!!
# Also do a linear least-squares fit of d(fc_hp, Q1, Q2, fc_lp, Q_lp) + constant gain offset g0!
params = [7000.0, Q1_ex, Q2_ex, 13000.0, Qlp_ex]
eps_p = [1e-2, 1e-6, 1e-6, 1e-2, 1e-6]
J = []
rhs = []
for f_hz, dh, _, _ in obs_f:
    h0 = H_db_param(f_hz, *params)
    row = [1.0] # constant offset
    for j in range(5):
        p2 = list(params); p2[j] += eps_p[j]
        row.append((H_db_param(f_hz, *p2) - h0) / eps_p[j])
    J.append(row); rhs.append(dh)
# Solve 6x6 normal equations
A = [[sum(J[r][i]*J[r][j] for r in range(len(J))) for j in range(6)] for i in range(6)]
b = [sum(J[r][i]*rhs[r] for r in range(len(J))) for i in range(6)]
for i in range(6): A[i][i] += 1e-18
M = [A[i] + [b[i]] for i in range(6)]
for i in range(6):
    p = max(range(i, 6), key=lambda r: abs(M[r][i]))
    M[i], M[p] = M[p], M[i]
    piv = M[i][i]
    for j in range(i, 7): M[i][j] /= piv
    for r in range(6):
        if r != i:
            f = M[r][i]
            for j in range(i, 7): M[r][j] -= f * M[i][j]
sol = [M[i][6] for i in range(6)]
res_fit = [rhs[r] - sum(J[r][j]*sol[j] for j in range(6)) for r in range(len(J))]
print(f"\n  5-param + gain fit to 10 frequencies (max_res={max(abs(v) for v in res_fit):.3e} dB):")
print(f"    g0    = {sol[0]:+.7f} dB")
print(f"    fc_hp = {7000.0 + sol[1]:.6f} Hz (d={sol[1]:+.6f})")
print(f"    Q1    = {Q1_ex + sol[2]:.8f} (exact={Q1_ex:.8f}, d={sol[2]:+.3e})")
print(f"    Q2    = {Q2_ex + sol[3]:.8f} (exact={Q2_ex:.8f}, d={sol[3]:+.3e})")
print(f"    fc_lp = {13000.0 + sol[4]:.6f} Hz (d={sol[4]:+.6f})")
print(f"    Q_lp  = {Qlp_ex + sol[5]:.8f} (exact={Qlp_ex:.8f}, d={sol[5]:+.3e})")

# =========================================================================
# 2. CHECK SCIPY REMEZ / EQUIRIPPLE FOR 48-TAP 4x TRUE-PEAK FIR!
# =========================================================================
print("\n=== 2. CHECK 48-TAP TRUE-PEAK FIR DESIGN ===")
try:
    import numpy as np
    from scipy.signal import remez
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
    h48_ref = np.zeros(48)
    for m in range(12):
        h48_ref[4*m + 0] = p18_fix[11 - m]
        h48_ref[4*m + 1] = p38[11 - m]
        h48_ref[4*m + 2] = p38[m]
        h48_ref[4*m + 3] = p18_fix[m]
    # Grid search remez(48, [0, fp, fs, 0.5], [1, 0], weight=[w0, 1]) * scale!
    best_r = (1e9, None)
    for fp in np.linspace(0.100, 0.115, 31):
        for fs in np.linspace(0.135, 0.155, 41):
            try:
                h = remez(48, [0.0, fp, fs, 0.5], [1.0, 0.0])
                sc = float(np.dot(h, h48_ref) / np.dot(h, h))
                err = float(np.max(np.abs(h * sc - h48_ref)))
                if err < best_r[0]:
                    best_r = (err, (fp, fs, sc, h * sc))
            except Exception:
                pass
    print(f"  Best scipy.signal.remez(48, W=[1,1]): fp={best_r[1][0]:.5f}, fs={best_r[1][1]:.5f}, sc={best_r[1][2]:.7f} (sc/4={best_r[1][2]/4:.7f}), max_err={best_r[0]:.3e}")
except ImportError:
    print("  scipy not installed; skipping remez grid search.")
