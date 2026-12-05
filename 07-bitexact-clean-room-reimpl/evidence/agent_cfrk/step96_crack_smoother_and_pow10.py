"""Step 96:
1) Check ABOVE & BELOW stall points of all 7 float32 smoother formulas at bs=512 and bs=256!
2) Find the EXACT s_db -> S formula that matches ALL 19*2=38 hysteresis (D, S) pairs AND HF512 blks 187..202 to 0 ULP!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for fn in ["expf", "exp2f", "__exp10f", "log10f", "logf", "log2f"]:
    f = getattr(libm, fn); f.argtypes = [ctypes.c_float]; f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]; acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
acc.vDSP_svesq.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

# 1. Check ABOVE and BELOW stall points of all 7 float32 smoothers!
print("=== 1. FLOAT32 SMOOTHER STALL ASYMMETRY (ABOVE vs BELOW) at bs=512 & bs=256 ===")
d_test = f32(-33.84190369) # 0xc2075e1c
for bs in [512, 256]:
    r = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
    omr = f32(1.0 - r)
    print(f"--- bs={bs} (r=0x{f2u(r):08x}, omr=0x{f2u(omr):08x}) ---")
    for name, fn in [
        ("df_fma", lambda D, d: float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(d-D)), ctypes.c_float(D)))),
        ("df_add", lambda D, d: f32(D + f32(omr * f32(d-D)))),
        ("fma1  ", lambda D, d: float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(D), ctypes.c_float(f32(omr*d))))),
        ("fma2  ", lambda D, d: float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(d), ctypes.c_float(f32(r*D))))),
        ("muladd", lambda D, d: f32(f32(r*D) + f32(omr*d))),
        ("dr_fma", lambda D, d: float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(f32(D-d)), ctypes.c_float(d)))),
        ("dr_add", lambda D, d: f32(d + f32(r * f32(D-d)))),
    ]:
        Da = f32(0.0); Db = f32(-120.0)
        for _ in range(400):
            Da = fn(Da, d_test); Db = fn(Db, d_test)
        # Note: negative float32, so u(d) - u(Da) is how many ULP ABOVE d!
        up = f2u(d_test) - f2u(Da)
        dn = f2u(Db) - f2u(d_test)
        mid_bias = (up - dn) * 0.5 * 3.8147
        print(f"  {name}: ABOVE={up:+2d} ULP, BELOW={-dn:+2d} ULP, GAP={up+dn:2d} ULP, mid_bias={mid_bias:+.2f} udB")

# 2. Check exact s_db -> S mapping on HF512 blks 187..202 AND LF512 blks 8..11 AND LF256 blks 17..24!
# First check ALL possible s_db -> S formulas for a given float32 D!
S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ov_hf  = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0), ("ControlFreakHF", 6, 0.0)]

# Check on exact D values from step95 (collect 8 points with exact ABOVE and BELOW u_ref!)
print("\n=== 2. CHECK ALL s_db -> S FORMULAS ON EXACT HYSTERESIS PAIRS (A, B) ===")
secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

# Also check if S_safe = 1.0f + 1e-6f vs S = S_det * blk_scale + S_det*1e-6f vs powf with different constants!
# Wait: also test Accelerate vForce vvpowf / vvexpf / vvexp2f / vvpowsf!
vforce = acc
try:
    vforce.vvexpf.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    vforce.vvexp2f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    vforce.vvpowf.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)]
    has_vf = True
except Exception:
    has_vf = False
print("has vForce:", has_vf)

# Test exact (D_a, D_b) from step95 for D = -32.5, -35.0, -37.5, -39.0 where we got S_powf_err=(0,+1), (0,0), (-1,-1), (+1,+1)!
test_Ds = [-31.5, -32.5, -36.0, -37.0, -37.5, -39.0]
obs = []
for D_tgt in test_Ds:
    rat_tgt = 10.0**(D_tgt / 20.0)
    A_f = 0.5 * rat_tgt / 0.898
    blk0 = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*107*i/512.0)) for i in range(512)]
    pair_u = []
    for L_s in [blk0*200, [0.0]*(100*512) + blk0*200]:
        sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
        r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
        st = len(L_s) - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
        idx = max(range(512), key=lambda i: abs(blk0[i]))
        x = blk0[idx]; y = sub_r[idx*2]
        u0 = f2u(f32(math.sqrt(max(0.0, (c1*x - y)/(c3*x**3)))))
        u_ref = u0
        for ds in range(-64, 65):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [max(-cl, min(cl, f32(v*sv))) for v in sub_in])
            w = array.array("f", [0.0]*1024)
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
            p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
            if oracle.compare_f32(sub_r, p)["diffs"] == 0:
                u_ref = u0 + ds; break
        pair_u.append(u_ref)
    obs.append((D_tgt, pair_u[0], pair_u[1]))

# For each candidate S(D) function, check if there exists ANY integer uD such that S(u2f(uD)) == uA AND S(u2f(uD+8)) == uB!
def make_cands():
    ln10_20 = f32(math.log(10.0) / 20.0)
    lg2_10_20 = f32(math.log2(10.0) / 20.0)
    ln10_40 = f32(math.log(10.0) / 40.0)
    lg2_10_40 = f32(math.log2(10.0) / 40.0)
    def vf_expf(x):
        xi = ctypes.c_float(x); xo = ctypes.c_float(0.0); n1 = ctypes.c_int(1)
        vforce.vvexpf(ctypes.byref(xo), ctypes.byref(xi), ctypes.byref(n1))
        return xo.value
    def vf_exp2f(x):
        xi = ctypes.c_float(x); xo = ctypes.c_float(0.0); n1 = ctypes.c_int(1)
        vforce.vvexp2f(ctypes.byref(xo), ctypes.byref(xi), ctypes.byref(n1))
        return xo.value
    return [
        ("powf(10, 0.5*(D+30)/20)*Ss",   lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(0.5*f32(D+30.0))/20.0)))) * S_safe)),
        ("powf(10, (D+30)/40)*Ss",       lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(D+30.0)/40.0)))) * S_safe)),
        ("powf(10, (D+30)*0.025)*Ss",    lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(D+30.0)*f32(0.025))))) * S_safe)),
        ("powf(10, fma(0.5,D,15)/20)",   lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(float(libm.fmaf(ctypes.c_float(0.5),ctypes.c_float(D),ctypes.c_float(15.0)))/20.0)))) * S_safe)),
        ("expf(0.5*(D+30)*ln10/20)",     lambda D: f32(float(libm.expf(ctypes.c_float(f32(f32(0.5*f32(D+30.0))*ln10_20)))) * S_safe)),
        ("expf((D+30)*ln10/40)",         lambda D: f32(float(libm.expf(ctypes.c_float(f32(f32(D+30.0)*ln10_40)))) * S_safe)),
        ("exp2f(0.5*(D+30)*lg2/20)",     lambda D: f32(float(libm.exp2f(ctypes.c_float(f32(f32(0.5*f32(D+30.0))*lg2_10_20)))) * S_safe)),
        ("exp2f((D+30)*lg2/40)",         lambda D: f32(float(libm.exp2f(ctypes.c_float(f32(f32(D+30.0)*lg2_10_40)))) * S_safe)),
        ("vvexpf(0.5*(D+30)*ln10/20)",   lambda D: f32(vf_expf(f32(f32(0.5*f32(D+30.0))*ln10_20)) * S_safe)),
        ("vvexp2f(0.5*(D+30)*lg2/20)",   lambda D: f32(vf_exp2f(f32(f32(0.5*f32(D+30.0))*lg2_10_20)) * S_safe)),
        ("expf(0.5*(D+30)*0.11512925)",  lambda D: f32(float(libm.expf(ctypes.c_float(f32(f32(0.5*f32(D+30.0))*f32(0.11512925))))) * S_safe)),
        ("powf_mul_f64_Ss",              lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(0.5*f32(D+30.0))/20.0)))) * (1.0 + 1e-6))),
        ("pow_d(10, 0.5*(D+30)/20)*Ss",  lambda D: f32(pow(10.0, 0.5*(D+30.0)/20.0) * S_safe)),
        # Also test LINEAR interpolation of S_det between D=-40 (0.5623413) and D=-30 (1.0)?? No, earlier we proved exponential!
        # Wait: what about 10^(s_db/20) where s_db = -5.0f * (D - (-30.0f)) / (-10.0f) = (D + 30.0f) * 0.5f, or linear interp in dB:
        # t = (D - (-40.0f)) / 10.0f; s_db = -5.0f + 5.0f * t = fmaf(t, 5.0f, -5.0f)!!
        ("t=(D+40)/10; fma(t,5,-5)",     lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(float(libm.fmaf(ctypes.c_float(f32(f32(D+40.0)/10.0)), ctypes.c_float(5.0), ctypes.c_float(-5.0)))/20.0)))) * S_safe)),
        ("t=(D+40)*0.1; -5+5*t",         lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(-5.0 + f32(5.0*f32(f32(D+40.0)*f32(0.1))))/20.0)))) * S_safe)),
        ("t=(D+40)*0.1; fma(t,5,-5)",    lambda D: f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(float(libm.fmaf(ctypes.c_float(f32(f32(D+40.0)*f32(0.1))), ctypes.c_float(5.0), ctypes.c_float(-5.0)))/20.0)))) * S_safe)),
        ("t=(D+40)*0.1; expf(s*ln10/20)",lambda D: f32(float(libm.expf(ctypes.c_float(f32(float(libm.fmaf(ctypes.c_float(f32(f32(D+40.0)*f32(0.1))), ctypes.c_float(5.0), ctypes.c_float(-5.0)))*ln10_20)))) * S_safe)),
    ]

for name, fn in make_cands():
    hits = 0; best_errs = []
    for D_tgt, uA, uB in obs:
        D_a_est = 2.0*(20.0*math.log10(u2f(uA)/float(S_safe))) - 30.0
        uD0 = f2u(f32(D_a_est))
        best = (999, 0, 0)
        for dD in range(-3, 4):
            for gap in [7, 8, 9]:
                eA = f2u(fn(u2f(uD0 + dD))) - uA
                eB = f2u(fn(u2f(uD0 + dD + gap))) - uB
                sc = abs(eA) + abs(eB)
                if sc < best[0]: best = (sc, eA, eB)
        if best[0] == 0: hits += 1
        best_errs.append((best[1], best[2]))
    print(f"  {name:30s}: exact={hits}/6 | best(eA,eB)={best_errs}")
