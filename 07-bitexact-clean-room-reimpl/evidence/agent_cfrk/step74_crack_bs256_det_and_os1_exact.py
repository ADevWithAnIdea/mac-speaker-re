"""Step 74:
1) Print EXACT S_ulp_err & D_err on bs=256 LF blocks 17..24 -> expose exact 1-3 ULP detector cause!
2) Fine-sweep Kaiser(half_n in [25.0..26.0]) AND Gauss-Newton refine OS1_HALF[0..24] on flavor=0 os=1
   -> test HF sat_only os=1 de=0!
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

# =========================================================================
# 1. INSPECT bs=256 LF BLOCKS 16..25 EXACT S_ulp_err & D_err!
# =========================================================================
print("=== 1. EXACT S_ulp_err & D_err ON bs=256 LF BLOCKS 16..25 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
N = 26 * 256
L = list(chs_in[0][:N]); R = list(chs_in[1][:N])
in_lf = oracle.interleave([chs_in[0][:N], chs_in[1][:N]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_256 = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=256, overrides=ov_lf_sat)

c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
S_safe = f32(1.0 + f32(1e-6))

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

bL = filt_vdsp(L); bR = filt_vdsp(R)
D = 0.0; n = 256; r_d = math.exp(-n / 4800.0)
for blk in range(26):
    st = blk * n
    ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
    eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
    rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
    d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
    D = r_d * D + (1.0 - r_d) * d_blk
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
    if 16 <= blk <= 25:
        sub_in = in_lf[st*2:(st+n)*2]; sub_r = r_256[st*2:(st+n)*2]
        def eval_s(s_try):
            is_try = f32(1.0 / s_try)
            u = array.array("f", [max(-cl, min(cl, f32(x * s_try))) for x in sub_in])
            w = array.array("f", [0.0]*(n*2))
            acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, n*2, 3)
            return array.array("f", [f32(w[i] * is_try) for i in range(n*2)])
        u0 = f2u(sv); best = (9999, u0)
        for ds in range(-16, 17):
            dc = oracle.compare_f32(sub_r, eval_s(u2f(u0 + ds)))["diffs"]
            if dc < best[0]: best = (dc, u0 + ds)
        S_ref = u2f(best[1])
        D_ref = 2.0 * (20.0 * math.log10(S_ref / float(S_safe))) - 30.0
        print(f"  bs=256 blk {blk:2d}: best_diffs={best[0]:3d}/512, S_ulp_err={u0-best[1]:+3d}, D_err={D-D_ref:+.7f} dB (D={D:+.4f}, d_blk={d_blk:+.3f})")

# =========================================================================
# 2. FINE-SWEEP Kaiser(half_n in [25.0..25.8]) & GAUSS-NEWTON ON OS1_HALF!
# =========================================================================
print("\n=== 2. FINE-SWEEP KAISER & GAUSS-NEWTON ON OS1_HALF ===")
def bessel_i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 45):
        term *= (x * 0.5 / k) ** 2
        s += term
        if term < 1e-16 * s: break
    return s

OS1_init = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864,  0.0,         -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616,  0.0,          0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.0,
]

for hni in range(2510, 2580, 5):
    hn = hni / 100.0
    # Quick golden-section on beta in [10.8, 11.8]
    lo, hi = 10.8, 11.8
    for _ in range(30):
        m1 = lo + (hi - lo) / 3.0; m2 = hi - (hi - lo) / 3.0
        def err_fn(beta):
            i0b = bessel_i0(beta)
            h = [bessel_i0(beta*math.sqrt(max(0.0,1.0-(n/hn)**2)))/i0b * (0.375 if n==0 else math.sin(math.pi*0.375*n)/(math.pi*n)) for n in range(25)]
            dc = h[0] + 2.0 * sum(h[1:])
            return max(abs(h[n]/dc - OS1_init[n]) for n in range(24) if n not in (8, 16))
        if err_fn(m1) < err_fn(m2): hi = m2
        else: lo = m1
    bm = 0.5*(lo + hi); em = err_fn(bm)
    if em < 6e-6:
        print(f"  Kaiser(hn={hn:.2f}, beta={bm:.5f}): max_tap_err={em:.3e}")

# ALSO: Direct Gauss-Newton on flavor=0 os=1 impulse response to refine OS1_HALF[0..23] to <1e-9!
# Note: flavor=0 impulse ONLY constrains autocorrelation y[k] = sum_j u[|j|]*u[|j-2k|] (24 eqs for 22 unknowns: u[0..23] without u[8], u[16], u[24])!
# Wait: 24 equations for 22 unknowns is OVERDETERMINED — Gauss-Newton solves it to exact machine precision!
imp = array.array("f", [0.0]*(512*2))
imp[64*2] = 0.5; imp[64*2+1] = 0.5
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_os = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_os0)

# Extract exact symmetric autocorrelation targets y_ref[0..23] (average +k and -k)!
y_ref = [0.5 * (ref_os[(88 + k)*2] + ref_os[(88 - k)*2]) for k in range(24)]
active_idx = [n for n in range(24) if n not in (8, 16)] # 22 unknowns!
u_vec = list(OS1_init)
u_vec[8] = 0.0; u_vec[16] = 0.0; u_vec[24] = 0.0

def eval_autocorr(u):
    # y[k] = sum_{j=-24..24} u[|j|] * u[|j - 2k|] for k = 0..23
    res = []
    for k in range(24):
        s = 0.0
        for j in range(-24, 25):
            jj = abs(j - 2*k)
            if jj <= 24:
                s += u[abs(j)] * u[jj]
        res.append(s)
    return res

for it in range(8):
    y_cur = eval_autocorr(u_vec)
    r_vec = [y_ref[k] - y_cur[k] for k in range(24)]
    max_r = max(abs(v) for v in r_vec)
    # Build 24 x 22 Jacobian numerically (exact analytical is trivial too)
    J = [[0.0]*22 for _ in range(24)]
    eps = 1e-7
    for col, idx in enumerate(active_idx):
        u_p = list(u_vec); u_p[idx] += eps
        yp = eval_autocorr(u_p)
        for row in range(24):
            J[row][col] = (yp[row] - y_cur[row]) / eps
    # Solve (J^T J + 1e-14 I) du = J^T r
    A = [[0.0]*22 for _ in range(22)]; b = [0.0]*22
    for i in range(22):
        A[i][i] = 1e-14
        for row in range(24):
            b[i] += J[row][i] * r_vec[row]
            for j in range(22): A[i][j] += J[row][i] * J[row][j]
    M = [A[i] + [b[i]] for i in range(22)]
    for i in range(22):
        # partial pivot
        p = max(range(i, 22), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        for j in range(i, 23): M[i][j] /= piv
        for r in range(22):
            if r != i:
                f = M[r][i]
                for j in range(i, 23): M[r][j] -= f * M[i][j]
    for col, idx in enumerate(active_idx):
        u_vec[idx] += M[col][22]
    print(f"  GN iter {it}: max_autocorr_err = {max_r:.3e}")

# Test refined u_vec on flavor=0 os=1 impulse!
filt = array.array("f", [f32(u_vec[abs(i - 24)]) for i in range(49)])
os_in = array.array("f", [0.0]*(48 + 1024))
os_in[48 + 2*64] = f32(2.0 * f32(0.5 * S_safe))
os_mid = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
os_mid2 = array.array("f", [0.0]*48 + list(os_mid))
os_out = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
inv_s = f32(1.0 / S_safe)
pred = array.array("f", [0.0]*(512*2))
for i in range(24, 512):
    v = f32(os_out[2*i] * inv_s)
    pred[i*2] = v; pred[i*2+1] = v
print(f"  Refined OS1_HALF on flavor=0 os=1 impulse: {oracle.fmt_cmp('', oracle.compare_f32(ref_os, pred))}")
for n in range(25):
    print(f"    u[{n:2d}] = {u_vec[n]:+.10f} ({hex(f2u(f32(u_vec[n])))})  diff_init={u_vec[n]-OS1_init[n]:+.3e}")
