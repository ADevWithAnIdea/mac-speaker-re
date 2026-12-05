"""Step 77: Final clean-room polish checks:
1) Regularized GN on OS1_HALF using BOTH flavor=0 impulse AND flavor=1 impulse -> test HF sat_only os=1 de=0!
2) Clean-room pure-sine (1k, 2k, 4k, 8k Hz) + impulse extraction of p18 -> check LF lim_only TP=1!
3) Check S_final when BOTH S_det < 1 and blk_pk > max_sat_lin: test (S_det + 1e-6)*(ms/pk + 1e-6) vs exact hex!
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

# =========================================================================
# 1. EXACT S_final WHEN BOTH S_det = -5 dB AND blk_pk = 2.0 (max_sat=1 dB)!
# =========================================================================
print("=== 1. EXACT S_final WHEN S_det = -5 dB AND blk_pk = 2.0 ===")
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])

s_both = array.array("f", [0.0]*((8192 + 512)*2))
for i in range(512):
    v = f32(2.0 * math.sin(2*math.pi*500*i/48000))
    s_both[(8192 + i)*2] = v; s_both[(8192 + i)*2 + 1] = v
pk_act = max(abs(s_both[(8192 + i)*2]) for i in range(512))
ov_ms1 = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 1.0)]
r_both = oracle.run_box("ControlFreakLF", s_both, 2, block_size=512, overrides=ov_ms1)[8192*2:]
in_blk = s_both[8192*2:]

# Find exact uint32 sv giving 0/1024!
for u_try in range(0x3ea18676, 0x3ea18695):
    sv = u2f(u_try); isv = f32(1.0 / sv)
    u = array.array("f", [max(-cl, min(cl, f32(x * sv))) for x in in_blk])
    w = array.array("f", [0.0]*len(in_blk))
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(in_blk), 3)
    p = array.array("f", [f32(w[i] * isv) for i in range(len(in_blk))])
    d = oracle.compare_f32(r_both, p)["diffs"]
    if d < 50:
        print(f"  sv={hex(u_try)} ({sv:.10f}): diffs={d}/1024")
S_det = f32(10.0**(-5.0/20.0)); ms_lin = f32(10.0**(1.0/20.0))
print(f"  Compare:")
print(f"    (S_det*(1+1e-6)) * (ms/pk + 1e-6) = {hex(f2u(f32(f32(S_det*f32(1+f32(1e-6))) * f32(f32(ms_lin/pk_act)+f32(1e-6)))))}")
print(f"    (S_det + 1e-6) * (ms/pk)          = {hex(f2u(f32(f32(S_det+f32(1e-6)) * f32(ms_lin/pk_act))))}")
print(f"    S_det * (ms/pk + 1e-6)            = {hex(f2u(f32(S_det * f32(f32(ms_lin/pk_act)+f32(1e-6)))))}")
print(f"    (S_det*(ms/pk)) + 1e-6            = {hex(f2u(f32(f32(S_det*f32(ms_lin/pk_act)) + f32(1e-6))))}")
print(f"    S_det*(1+1e-6)*(ms/pk) + 1e-6     = {hex(f2u(f32(f32(f32(S_det*f32(1+f32(1e-6)))*f32(ms_lin/pk_act)) + f32(1e-6))))}")

# =========================================================================
# 2. REGULARIZED GN ON OS1_HALF USING BOTH flavor=0 & flavor=1 IMPULSES!
# =========================================================================
print("\n=== 2. REGULARIZED GN ON OS1_HALF (flavor=0 + flavor=1 IMPULSES) ===")
# For impulse A=1.0 at t=64:
#   flavor=0 gives y0[k] = sum_j u[|j|]*u[|j - 2k|]
#   flavor=1 gives y1[k] = sum_j u[|j|]*(c1*v[j] - c3*v[j]^3) where v[j] = 2*A*u[|j|] (scaled by S_safe)!
# Notice v[j]^3 = 8*A^3*u[|j|]^3 breaks the phase/spectral ambiguity of autocorrelation COMPLETELY!
imp0 = array.array("f", [0.0]*(512*2)); imp0[64*2] = 0.5; imp0[64*2+1] = 0.5
imp1 = array.array("f", [0.0]*(512*2)); imp1[64*2] = 1.0; imp1[64*2+1] = 1.0
ov_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
ov_f1 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
r0 = oracle.run_box("ControlFreakHF", imp0, 2, block_size=512, overrides=ov_f0)
r1 = oracle.run_box("ControlFreakHF", imp1, 2, block_size=512, overrides=ov_f1)

# Targets:
#   For imp0 (A=0.5): y0_ref[k] = 0.5*(r0[(88+k)*2] + r0[(88-k)*2]) = sum_j u[|j|]*u[|j-2k|]
#   For imp1 (A=1.0): y1_ref[k] = 0.5*(r1[(88+k)*2] + r1[(88-k)*2]) = sum_j u[|j-2k|]*(c1*(2*u[|j|]) - c3*(2*S_safe*u[|j|])^3/S_safe)
#   Wait: cubic residual dy[k] = (c1 * (2*y0_ref[k]) - y1_ref[k]) / (8 * c3 * S_safe^2) = sum_j u[|j|]^3 * u[|j - 2k|]!
#   48 equations (24 linear autocorr + 24 cubic autocorr) for 22 unknowns!!
S_safe = f32(1.0 + f32(1e-6))
y0_ref = [0.5*(r0[(88+k)*2] + r0[(88-k)*2]) for k in range(24)]
y1_ref = [0.5*(r1[(88+k)*2] + r1[(88-k)*2]) for k in range(24)]
yc_ref = [(float(c1) * 2.0 * y0_ref[k] - y1_ref[k]) / (8.0 * float(c3) * float(S_safe)**2) for k in range(24)]

OS1_init = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864,  0.0,         -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616,  0.0,          0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.0,
]
active_idx = [n for n in range(24) if n not in (8, 16)]
u_vec = list(OS1_init)

def eval_both(u):
    res = []
    for k in range(24):
        s0 = 0.0; sc = 0.0
        for j in range(-24, 25):
            jj = abs(j - 2*k)
            if jj <= 24:
                uj = u[abs(j)]
                s0 += uj * u[jj]
                sc += (uj**3) * u[jj]
        res.append(s0); res.append(sc)
    return res

tgt = []
for k in range(24): tgt.append(y0_ref[k]); tgt.append(yc_ref[k])

for it in range(10):
    y_cur = eval_both(u_vec)
    r_vec = [tgt[i] - y_cur[i] for i in range(48)]
    J = [[0.0]*22 for _ in range(48)]
    eps = 1e-7
    for col, idx in enumerate(active_idx):
        up = list(u_vec); up[idx] += eps
        yp = eval_both(up)
        for row in range(48): J[row][col] = (yp[row] - y_cur[row]) / eps
    A = [[0.0]*22 for _ in range(22)]; b = [0.0]*22
    for i in range(22):
        A[i][i] = 1e-16
        for row in range(48):
            b[i] += J[row][i] * r_vec[row]
            for j in range(22): A[i][j] += J[row][i] * J[row][j]
    M = [A[i] + [b[i]] for i in range(22)]
    for i in range(22):
        p = max(range(i, 22), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        for j in range(i, 23): M[i][j] /= piv
        for r in range(22):
            if r != i:
                f = M[r][i]
                for j in range(i, 23): M[r][j] -= f * M[i][j]
    for col, idx in enumerate(active_idx): u_vec[idx] += M[col][22]
    if it in (0, 4, 9):
        print(f"  GN iter {it}: max_y0_err={max(abs(r_vec[2*k]) for k in range(24)):.3e}, max_yc_err={max(abs(r_vec[2*k+1]) for k in range(24)):.3e}")

# Verify u_vec on BOTH r0 (flavor=0) AND r1 (flavor=1)!
filt = array.array("f", [f32(u_vec[abs(i - 24)]) for i in range(49)])
inv_s = f32(1.0 / S_safe)
for tag, imp_a, r_ref, fl in [("flavor=0", imp0, r0, 0), ("flavor=1", imp1, r1, 1)]:
    os_in = array.array("f", [0.0]*(48 + 1024))
    os_in[48 + 2*64] = f32(2.0 * f32(imp_a[64*2] * S_safe))
    os_mid = array.array("f", [0.0]*1024)
    prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
    if fl == 1:
        acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(os_mid), 1, as_f32_ptr(os_mid), 1, 1024, 3)
    os_mid2 = array.array("f", [0.0]*48 + list(os_mid))
    os_out = array.array("f", [0.0]*1024)
    prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
    pred = array.array("f", [0.0]*(512*2))
    for i in range(24, 512):
        v = f32(os_out[2*i] * inv_s)
        pred[i*2] = v; pred[i*2+1] = v
    print(f"  Refined OS1_HALF on {tag}: {oracle.fmt_cmp('', oracle.compare_f32(r_ref, pred))}")

print("  Refined OS1_HALF[0..24]:")
for n in range(25):
    print(f"    u[{n:2d}] = {u_vec[n]:+.10f}f  /* {hex(f2u(f32(u_vec[n])))}  diff_init={u_vec[n]-OS1_init[n]:+.3e} */")
