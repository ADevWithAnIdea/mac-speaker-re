"""Step 69:
1) Inspect HF sat_only os=0 de=0 blocks 185..205 AND LF blk 8..11 simultaneously -> crack exact 0-ULP detector!
2) Inspect the exact 71 diffs of LF lim_only TP=1 + test double-precision TP1 dot product!
3) Inspect HF flavor=0 os=1 de=0 impulse response to see if OS1_HALF taps explain the 1.49e-8 error!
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
acc.vDSP_rmsqv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)

# =========================================================================
# 1. INSPECT HF sat_only os=0 de=0 AROUND BLK 185..205!
# =========================================================================
print("=== 1. INSPECT HF sat_only os=0 de=0 AT BLOCKS 185..205 ===")
n_hf_f = 210 * 512
in_hf = oracle.interleave([chs_in[2][:n_hf_f], chs_in[3][:n_hf_f]])
ov_hf0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0)]
r_hf = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf0)

c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
S_safe = f32(1.0 + f32(1e-6))

def butter_secs():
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
            secs.append((b0, b1, b0, a1, a2))
    return secs

def filt_vdsp(x_arr, secs):
    c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
    setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
    delay = (ctypes.c_float * (2 * len(secs) + 2))()
    xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return list(ya)

L_hf = list(chs_in[2][:n_hf_f]); R_hf = list(chs_in[3][:n_hf_f])
bL_hf = filt_vdsp(L_hf, butter_secs()); bR_hf = filt_vdsp(R_hf, butter_secs())

D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
for blk in range(210):
    st = blk * n
    ef = sum(L_hf[i]*L_hf[i] + R_hf[i]*R_hf[i] for i in range(st, st+n))
    eb = sum(bL_hf[i]*bL_hf[i] + bR_hf[i]*bR_hf[i] for i in range(st, st+n))
    rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
    d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
    D = r_d * D + (1.0 - r_d) * d_blk
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    sv = f32(pow(10.0, s_db / 20.0) * float(S_safe))
    isv = f32(1.0 / sv)
    if 184 <= blk <= 202:
        # Compare pred vs ref on this block, AND find exact S_ref!
        sub_in = in_hf[st*2:(st+n)*2]; sub_r = r_hf[st*2:(st+n)*2]
        def eval_s(s_try):
            is_try = f32(1.0 / s_try)
            u = array.array("f", [max(-cl, min(cl, f32(x * s_try))) for x in sub_in])
            w = array.array("f", [0.0]*(n*2))
            acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, n*2, 3)
            return array.array("f", [f32(w[i] * is_try) for i in range(n*2)])
        c0 = oracle.compare_f32(sub_r, eval_s(sv))
        # Find exact S_ref within ±32 ULP of sv!
        u0 = f2u(sv); best = (c0["diffs"], u0)
        for ds in range(-32, 33):
            if ds == 0: continue
            dc = oracle.compare_f32(sub_r, eval_s(u2f(u0 + ds)))["diffs"]
            if dc < best[0]: best = (dc, u0 + ds)
        print(f"  HF blk {blk:3d}: d_blk={d_blk:+7.3f}, D={D:+8.4f}, pred_diffs={c0['diffs']:4d}, best_diffs={best[0]:4d}, S_ulp_err={u0 - best[1]:+3d} (sv={hex(u0)}, ref={hex(best[1])})")

# =========================================================================
# 2. INSPECT EXACT 71 DIFFS OF LF lim_only TP=1 + TEST DOUBLE-PRECISION TP1!
# =========================================================================
print("\n=== 2. INSPECT EXACT 71 DIFFS OF LF lim_only TP=1 ===")
c0_i, c1_i = 95232, 97792
L_sl = chs_in[0][c0_i:c1_i]; R_sl = chs_in[1][c0_i:c1_i]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

p18_fix = [
    -0.008985052,  0.016120173, -0.028804940,  0.051531751,
    -0.110726977,  1.052304268,  0.148649097, -0.064348511,
     0.035940055, -0.021273397,  0.011891911,  0.001849819,
]
TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370,
]
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

# Compute exact g_inst_pred vs g_sm_pred on the 71 diffs!
phases = [
    array.array("f", [f32(p18_fix[11 - m])   for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m])  for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])       for m in range(12)]),
    array.array("f", [f32(p18_fix[m])        for m in range(12)]),
]
pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
for ch_arr in (L_sl, R_sl):
    pad = array.array("f", [0.0]*11 + list(ch_arr))
    for hp in phases:
        out_p = array.array("f", [0.0]*M)
        prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
        for i in range(M):
            a = abs(out_p[i])
            if a > pk[i]: pk[i] = a
g_inst = [f32(T_eff_lf / pk[i]) if pk[i] > T_eff_lf else 1.0 for i in range(M)]
g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
g_in = array.array("f", [1.0]*23 + g_hold)
g_sm = array.array("f", [0.0]*M)
prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
diff_frames = []
for i in range(1024, 1536):
    pL = f32(L_sl[i-24] * g_sm[i]); pR = f32(R_sl[i-24] * g_sm[i])
    dL = f2u(r1[i*2]) - f2u(pL); dR = f2u(r1[i*2+1]) - f2u(pR)
    if dL != 0 or dR != 0:
        diff_frames.append((i, dL, dR, hex(f2u(g_hold[i]))))
print(f"  Total diff frames: {len(diff_frames)} (range [{diff_frames[0][0]}..{diff_frames[-1][0]}])")
for row in diff_frames[:10] + diff_frames[-5:]:
    print(f"    i={row[0]}: dL={row[1]:+2d}, dR={row[2]:+2d}, g_hold={row[3]}")

# =========================================================================
# 3. CHECK HF flavor=0 os=1 de=0 IMPULSE RESPONSE vs OUR OS1_HALF!
# =========================================================================
print("\n=== 3. CHECK HF flavor=0 os=1 de=0 IMPULSE RESPONSE ===")
imp = array.array("f", [0.0]*(512*2))
imp[64*2] = 0.5; imp[64*2+1] = 0.5
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_os = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_os0)

from stages.stage09_cfrk import Stage09ControlFreak
st_os = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, enable_sat=1, os_mode=1, sat_flavor=0, deesser_strength=0.0)
pred_os = st_os.process_interleaved(imp, block_size=512)
print(f"  flavor=0 os=1 impulse=0.5 @ t=64: {oracle.fmt_cmp('', oracle.compare_f32(ref_os, pred_os))}")
# Print peak and neighbors around t=64+24=88!
for d in range(-6, 7):
    i = 88 + d
    print(f"    lag={d:+2d}: ref={ref_os[i*2]:+.10f}  pred={pred_os[i*2]:+.10f}  diff={ref_os[i*2]-pred_os[i*2]:+.3e}")
