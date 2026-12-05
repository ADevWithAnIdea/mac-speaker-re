"""Step 71:
1) Test ALL dB->linear & log->dB formulas + 3-tier biquad on ALL 20 EXACT S_ref targets!
2) Refine OS1_HALF[0..24] via Gauss-Newton on flavor=0 os=1 impulse -> test HF sat_only os=1 de=0!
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
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.log2f.argtypes  = [ctypes.c_float]; libm.log2f.restype  = ctypes.c_float
libm.logf.argtypes   = [ctypes.c_float]; libm.logf.restype   = ctypes.c_float
libm.expf.argtypes   = [ctypes.c_float]; libm.expf.restype   = ctypes.c_float
libm.exp2f.argtypes  = [ctypes.c_float]; libm.exp2f.restype  = ctypes.c_float
libm.powf.argtypes   = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.__exp10f.argtypes = [ctypes.c_float]; libm.__exp10f.restype = ctypes.c_float
libm.__exp10.argtypes  = [ctypes.c_double]; libm.__exp10.restype  = ctypes.c_double

LF_REFS = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}
HF_REFS = {
    187: 0x3f173d43, 188: 0x3f1f9ace, 189: 0x3f27bc12, 190: 0x3f325646,
    191: 0x3f3b6081, 192: 0x3f42eec1, 193: 0x3f48aa2b, 194: 0x3f4bc866,
    195: 0x3f4d09cd, 196: 0x3f4bb6c8, 197: 0x3f4966c6, 198: 0x3f46bb03,
    199: 0x3f43c3da, 200: 0x3f40f97e, 201: 0x3f3d1dcf, 202: 0x3f3a5c4a,
}

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
L_lf = list(chs_in[0][:12*512]); R_lf = list(chs_in[1][:12*512])
L_hf = list(chs_in[2][:203*512]); R_hf = list(chs_in[3][:203*512])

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
    return ya

secs0 = butter_secs()
bL_lf = filt_vdsp(L_lf, secs0); bR_lf = filt_vdsp(R_lf, secs0)
bL_hf = filt_vdsp(L_hf, secs0); bR_hf = filt_vdsp(R_hf, secs0)

# Precompute D_f64[blk] AND inspect exact (D_ref - D_f64) in dB for ALL 20 blocks!!
print("=== 1. EXACT (D_f64 - D_ref) IN dB FOR ALL 20 BLOCKS ===")
S_safe = f32(1.0 + f32(1e-6))
for tag, L, R, bL, bR, refs in [("LF", L_lf, R_lf, bL_lf, bR_lf, LF_REFS), ("HF", L_hf, R_hf, bL_hf, bR_hf, HF_REFS)]:
    D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
    prev_derr = None
    for blk in range(max(refs.keys()) + 1):
        st = blk * n
        ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
        eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
        rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
        d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
        D = r_d * D + (1.0 - r_d) * d_blk
        if blk in refs:
            S_ref = u2f(refs[blk])
            D_ref = 2.0 * (20.0 * math.log10(S_ref / float(S_safe))) - 30.0
            derr = D - D_ref
            # Compute implied per-block d_blk error = (derr - r_d*prev_derr)/(1-r_d)
            blk_err_s = f"  implied_dblk_err={(derr - r_d*prev_derr)/(1-r_d):+.7f} dB" if prev_derr is not None else ""
            print(f"  {tag} blk {blk:3d}: D_err={derr:+.7f} dB, S_ulp={f2u(f32(pow(10,0.5*(D+30)/20)*float(S_safe)))-refs[blk]:+2d}, rf={rf:.5f}, rb={rb:.5f}{blk_err_s}")
            prev_derr = derr

# Test alternative dB->linear functions AND float32 s_db on ALL 20 targets!
print("\n=== 2. TEST dB->LINEAR FUNCTIONS ON ALL 20 TARGETS ===")
def test_db2lin(name, fn):
    errs = []
    for L, R, bL, bR, refs in [(L_lf, R_lf, bL_lf, bR_lf, LF_REFS), (L_hf, R_hf, bL_hf, bR_hf, HF_REFS)]:
        D = 0.0; n = 512; r_d = math.exp(-n / 4800.0)
        for blk in range(max(refs.keys()) + 1):
            st = blk * n
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
            rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
            d_blk = 20.0 * math.log10(rb / (rf + 1e-6) + 1e-6)
            D = r_d * D + (1.0 - r_d) * d_blk
            if blk in refs:
                s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                sv = fn(s_db)
                errs.append(f2u(sv) - refs[blk])
    nz = sum(1 for e in errs if e != 0)
    print(f"  {name:28s}: nz={nz:2d}/20 max={max(abs(e) for e in errs):2d} | LF={errs[:4]} | HF[:8]={errs[4:12]}")

test_db2lin("pow(10, s/20)*S_safe",       lambda s: f32(pow(10.0, s/20.0) * float(S_safe)))
test_db2lin("powf(10, f32(s)/20)*S_safe", lambda s: f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(s)/20.0))) * S_safe))
test_db2lin("expf(f32(s)*ln10/20)*safe",  lambda s: f32(libm.expf(ctypes.c_float(f32(f32(s) * f32(math.log(10.0)/20.0)))) * S_safe))
test_db2lin("exp2f(f32(s)*lg2_10/20)*sf", lambda s: f32(libm.exp2f(ctypes.c_float(f32(f32(s) * f32(math.log2(10.0)/20.0)))) * S_safe))
test_db2lin("__exp10f(f32(s)/20)*S_safe", lambda s: f32(libm.__exp10f(ctypes.c_float(f32(f32(s)/20.0))) * S_safe))

# =========================================================================
# 3. GAUSS-NEWTON REFINEMENT OF OS1_HALF[0..24] ON flavor=0 os=1 IMPULSE!
# =========================================================================
print("\n=== 3. REFINE OS1_HALF[0..24] ON flavor=0 os=1 IMPULSE ===")
imp = array.array("f", [0.0]*(512*2))
imp[64*2] = 0.5; imp[64*2+1] = 0.5
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_os = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_os0)

# Extract exact symmetric target autocorrelation y[k] = ref_os[(88 + k)*2] / 0.5 for k = 0..24!
# Wait: for impulse = 0.5 at t=64:
#   upsample (2x zero-stuffed with gain 2.0): x_up[n] = 2 * 0.5 * u[|n - 2*64 - 24|] = u[|n - 152|]!
#   downsample: y_dn[2*i] = sum_{m=0..48} u[|m-24|] * x_up[2*i - m]
#   At i = 88 + k (lag k = -24..+24): y_dn[2*(88+k)] = sum_{j=-24..+24} u[|j|] * u[|j - 2*k|]!
#   Note: because input was 0.5, ref_os[(88+k)*2] = 0.5 * 2 * sum_j u[|j|]*u[|j-2k|] = sum_j u[|j|]*u[|j-2k|]?!
#   CHECK k=0: sum_{j=-24..+24} u[|j|]^2 = u[0]^2 + 2*sum_{j=1..24} u[j]^2!
OS1_init = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000000,
]
print(f"  Check k=0: 2*0.5*sum(u^2) = {OS1_init[0]**2 + 2*sum(v*v for v in OS1_init[1:]):.10f} vs ref_os[88*2] = {ref_os[88*2]:.10f}")
# Wait: 0.5 * (2 * sum u^2) = sum u^2 = 0.3517505! YES! Because input=0.5 and zero-stuff gain=2.0 -> 0.5*2 = 1.0!
# Check ALL lags k = 0..24: notice there are 25 equations y[0..24] for 25 unknowns u[0..24] (with u[24]=0, 24 equations for 24 unknowns)!
# Wait: y[k] = sum_{j=-24..24} u[|j|] * u[|j - 2*k|]! Notice EVEN u[2m] ONLY couples to EVEN u[2m'], and ODD u[2m+1] ONLY couples to ODD u[2m'+1]!!
# OH!! Let's check what u[0..24] ACTUALLY IS (Blackman/Kaiser/Hann windowed sinc at fc = 18/96 = 3/16?!)!
# Look at u[0] = 0.375000 = 3/8 = 2 * 18/96!!
# Look at u[8] ≈ 0, u[16] ≈ 0, u[24] = 0!!
# sin(2*pi*(3/16)*n) / (pi*n) has EXACT ZEROS at (3/8)*n = integer -> n = 8, 16, 24!!
# COMPUTE w[n] = u[n] / (sinc_3_8(n)) FOR n = 0..23!!
print("  Window w[n] = u[n] / (0.375 * sinc(0.375 * n)) for n = 0..23:")
ws = []
for n_i in range(24):
    if n_i == 0:
        sinc_v = 0.375
    else:
        sinc_v = math.sin(math.pi * 0.375 * n_i) / (math.pi * n_i)
    if abs(sinc_v) > 1e-6:
        w = OS1_init[n_i] / sinc_v
        ws.append((n_i, w))
        # Compare against Kaiser(beta) / Blackman / Blackman-Harris / Hann!
        t = n_i / 24.0
        w_hann = 0.5 * (1.0 + math.cos(math.pi * t))
        w_blk  = 0.42 + 0.5 * math.cos(math.pi * t) + 0.08 * math.cos(2.0 * math.pi * t)
        print(f"    n={n_i:2d}: u={OS1_init[n_i]:+.9f}, w={w:.8f}, hann={w_hann:.8f}, blackman={w_blk:.8f}")
