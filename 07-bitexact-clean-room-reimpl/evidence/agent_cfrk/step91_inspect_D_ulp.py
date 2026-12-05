"""Step 91: Inspect EXACT float32 ULP of D_ref vs D_sim across L5, L2, H5, and test:
- 3-tier LsmBiquad (from libstage09.dylib / inline) vs vDSP_biquad vs vDSP_biquadD vs TDF-II
- Section orders (s0->s1->lp, s1->s0->lp, lp->s0->s1, lp->s1->s0)
- Bilinear f64 vs f32 vs RBJ f64 vs f32 coeffs
- RMS: svesq, measqv, rmsqv, interleaved svesq, max(L,R), avg(L,R)
- d_blk: log10f, 10*log10f(e_bp/(e_full+...)), fast_log?
- D update: df_fma, fma1, d_sub_rf, non-fma, double D, float D, r = expf vs exp(-n/tau)
- s_db -> S: powf, exp2f, expf, __exp10f, fast_pow?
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

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]; acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
acc.vDSP_svesq.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
acc.vDSP_measqv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for fn in ["expf", "log10f", "sqrtf", "exp2f", "log2f", "logf", "__exp10f"]:
    f = getattr(libm, fn); f.argtypes = [ctypes.c_float]; f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ov_hf  = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0), ("ControlFreakHF", 6, 0.0)]

# Check on H5 blks 187..202: what float32 D values map to u_ref?
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
c9 = oracle.read_f32(cap_dir / "08_Tone3.f32")
ch = oracle.deinterleave(c9, 4)
lf_in = oracle.interleave([ch[0], ch[1]])
hf_in = oracle.interleave([ch[2], ch[3]])
r_lf512 = oracle.run_box("ControlFreakLF", lf_in[:12*512*2], 2, block_size=512, overrides=ov_sat)
r_hf512 = oracle.run_box("ControlFreakHF", hf_in[:205*512*2], 2, block_size=512, overrides=ov_hf)

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])

def get_vdsp(L_arr, s_list):
    setup = acc.vDSP_biquad_CreateSetup((ctypes.c_double*15)(*s_list), 3)
    delay = (ctypes.c_float*8)()
    xa = array.array("f", L_arr); ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def find_exact_S(sub_in, sub_r, u_guess):
    hits = []
    for ds in range(-24, 25):
        sv = u2f(u_guess+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*len(sub_in))
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(sub_in), 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(len(sub_in))])
        if oracle.compare_f32(sub_r, p)["diffs"] == 0:
            hits.append(u_guess + ds)
    return hits[0] if hits else None

# Print exact D_sim vs ALL nearby float32 D values that map to u_ref on H5 blks 187..202 and L5 blks 8..11!
def inspect_D(name, L, R, full_in, full_r, bs, blks):
    yaL = get_vdsp(L, secs); yaR = get_vdsp(R, secs)
    r = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
    omr = f32(1.0 - r); eps = f32(1e-6)
    D64 = 0.0; D32 = f32(0.0)
    print(f"\n=== {name}: Check whether u_ref is EVEN REACHABLE by ANY float32 D! ===")
    for blk in range(max(blks)+1):
        st = blk*bs
        ef64 = sum(L[i]*L[i]+R[i]*R[i] for i in range(st, st+bs))
        eb64 = sum(yaL[i]*yaL[i]+yaR[i]*yaR[i] for i in range(st, st+bs))
        rf64 = math.sqrt(ef64/(2*bs)); rb64 = math.sqrt(eb64/(2*bs))
        d64 = 20.0*math.log10(rb64/(rf64+1e-6)+1e-6)
        D64 = r*D64 + (1-r)*d64

        subL = array.array("f", L[st:st+bs]); subR = array.array("f", R[st:st+bs])
        subYL = array.array("f", yaL[st:st+bs]); subYR = array.array("f", yaR[st:st+bs])
        o1, o2, o3, o4 = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        acc.vDSP_svesq(as_f32_ptr(subL), 1, ctypes.byref(o1), bs)
        acc.vDSP_svesq(as_f32_ptr(subR), 1, ctypes.byref(o2), bs)
        acc.vDSP_svesq(as_f32_ptr(subYL), 1, ctypes.byref(o3), bs)
        acc.vDSP_svesq(as_f32_ptr(subYR), 1, ctypes.byref(o4), bs)
        rf32 = float(libm.sqrtf(ctypes.c_float(f32(f32(o1.value+o2.value)/f32(2*bs)))))
        rb32 = float(libm.sqrtf(ctypes.c_float(f32(f32(o3.value+o4.value)/f32(2*bs)))))
        d32 = f32(20.0 * float(libm.log10f(ctypes.c_float(f32(f32(rb32/f32(rf32+eps))+eps)))))
        D32 = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(d32 - D32)), ctypes.c_float(D32)))

        if blk in blks:
            u64 = f2u(f32(pow(10.0, 0.5*(D64+30)/20.0)*float(S_safe)))
            u_ref = find_exact_S(full_in[st*2:(st+bs)*2], full_r[st*2:(st+bs)*2], u64)
            # Check which float32 D values near D32 map to u_ref via powf!
            uD0 = f2u(D32)
            # Note D is negative, so uD+1 is MORE NEGATIVE!
            mapped = []
            for dD in range(-3, 4):
                Dv = u2f(uD0 + dD)
                s_db = f32(0.5 * f32(Dv + 30.0))
                u_p = f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db/20.0)))) * float(S_safe)))
                mapped.append((dD, u_p - u_ref))
            print(f"  blk={blk:3d}: D64={D64:+.7f} D32={D32:+.7f} | (dD_f32_ulp -> S_err_ulp): {mapped}")

inspect_D("LF512", ch[0][:12*512], ch[1][:12*512], lf_in, r_lf512, 512, [8,9,10,11])
inspect_D("HF512", ch[2][:205*512], ch[3][:205*512], hf_in, r_hf512, 512, list(range(187, 203)))
