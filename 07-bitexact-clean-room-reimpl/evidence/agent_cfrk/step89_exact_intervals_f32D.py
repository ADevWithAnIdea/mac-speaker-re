"""Step 89: Test float32 D (and exact [ds_min, ds_max] ranges!) on:
1) step84 Section 2 (16 points across rat in [2^-6, 2^-5])
2) LF512 blk 8..11, LF256 blk 17..24, HF512 blk 187..202 (using FULL matching intervals [lo, hi]!)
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

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]; libm.sqrtf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float
libm.exp2f.argtypes = [ctypes.c_float]; libm.exp2f.restype = ctypes.c_float
libm.logf.argtypes = [ctypes.c_float]; libm.logf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ov_hf  = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0), ("ControlFreakHF", 6, 0.0)]

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

def get_biquad_out(L_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_arr); ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def find_exact_S_interval(sub_in, sub_r, u_guess):
    hits = []
    for ds in range(-24, 25):
        sv = u2f(u_guess+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*len(sub_in))
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(sub_in), 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(len(sub_in))])
        if oracle.compare_f32(sub_r, p)["diffs"] == 0:
            hits.append(u_guess + ds)
    return (min(hits), max(hits)) if hits else None

def vdsp_svesq_val(arr, st, n):
    sub = array.array("f", arr[st:st+n])
    out = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(sub), 1, ctypes.byref(out), n)
    return out.value

print("=== 1. STEADY-STATE 16-POINT RAT SWEEP: EXACT INTERVAL vs f64 vs f32 D ===")
N_ss = 30720; kf = 107
r512 = float(libm.expf(ctypes.c_float(f32(-512.0/4800.0))))
omr = f32(1.0 - r512)
eps = f32(1e-6)
ss_cases = []
for j in range(16):
    m_tgt = 1.0 + j / 16.0
    rat_tgt = m_tgt * (2.0**-6)
    A_f = 0.5 * rat_tgt / 0.898
    L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
    ya = get_biquad_out(L_s)
    D64 = 0.0; D_f1 = f32(0.0); D_df = f32(0.0); D_ma = f32(0.0); D_dr = f32(0.0)
    for blk in range(N_ss // 512):
        s_i = blk * 512
        rf64 = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb64 = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
        d64 = 20.0 * math.log10(rb64/(rf64+1e-6)+1e-6)
        D64 = r512*D64 + (1.0-r512)*d64

        ef = vdsp_svesq_val(L_s, s_i, 512); eb = vdsp_svesq_val(ya, s_i, 512)
        rf32 = float(libm.sqrtf(ctypes.c_float(f32(ef / f32(512.0)))))
        rb32 = float(libm.sqrtf(ctypes.c_float(f32(eb / f32(512.0)))))
        rat32 = f32(f32(rb32 / f32(rf32 + eps)) + eps)
        d32 = f32(20.0 * float(libm.log10f(ctypes.c_float(rat32))))
        D_f1 = float(libm.fmaf(ctypes.c_float(r512), ctypes.c_float(D_f1), ctypes.c_float(f32(omr * d32))))
        D_df = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(d32 - D_df)), ctypes.c_float(D_df)))
        D_ma = f32(f32(r512 * D_ma) + f32(omr * d32))
        D_dr = float(libm.fmaf(ctypes.c_float(r512), ctypes.c_float(f32(D_dr - d32)), ctypes.c_float(d32)))
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    u64 = f2u(f32(pow(10.0, 0.5*(D64+30.0)/20.0)*float(S_safe)))
    iv = find_exact_S_interval(sub_in, sub_r, u64)
    def d2u(Dv):
        s_db = f32(0.5 * f32(Dv + 30.0))
        return f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0)))) * float(S_safe)))
    def dist(u, iv):
        if iv is None: return 999
        if iv[0] <= u <= iv[1]: return 0
        return u - iv[1] if u > iv[1] else u - iv[0]
    print(f"  j={j:2d} iv_w={iv[1]-iv[0]+1 if iv else -1:2d}: f64={dist(u64,iv):+3d} | f32_f1={dist(d2u(D_f1),iv):+3d} | f32_df={dist(d2u(D_df),iv):+3d} | f32_ma={dist(d2u(D_ma),iv):+3d} | f32_dr={dist(d2u(D_dr),iv):+3d}")

print("\n=== 2. REAL AUDIO EXACT MATCHING INTERVALS [lo, hi] ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
c9 = oracle.read_f32(cap_dir / "08_Tone3.f32")
ch = oracle.deinterleave(c9, 4)
lf_in = oracle.interleave([ch[0], ch[1]])
hf_in = oracle.interleave([ch[2], ch[3]])
r_lf512 = oracle.run_box("ControlFreakLF", lf_in[:12*512*2], 2, block_size=512, overrides=ov_sat)
r_lf256 = oracle.run_box("ControlFreakLF", lf_in[:25*256*2], 2, block_size=256, overrides=ov_sat)
r_hf512 = oracle.run_box("ControlFreakHF", hf_in[:205*512*2], 2, block_size=512, overrides=ov_hf)

def check_real(name, L, R, full_in, full_r, bs, blks):
    yaL = get_biquad_out(L); yaR = get_biquad_out(R)
    r = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
    omr = f32(1.0 - r)
    D64 = 0.0; D_f1 = D_df = D_ma = D_dr = f32(0.0)
    print(f"\n--- {name} ---")
    for blk in range(max(blks)+1):
        st = blk * bs
        rf64 = math.sqrt(sum(L[i]*L[i]+R[i]*R[i] for i in range(st, st+bs))/(2*bs))
        rb64 = math.sqrt(sum(yaL[i]*yaL[i]+yaR[i]*yaR[i] for i in range(st, st+bs))/(2*bs))
        D64 = r*D64 + (1.0-r)*(20.0*math.log10(rb64/(rf64+1e-6)+1e-6))

        ef = f32(vdsp_svesq_val(L, st, bs) + vdsp_svesq_val(R, st, bs))
        eb = f32(vdsp_svesq_val(yaL, st, bs) + vdsp_svesq_val(yaR, st, bs))
        rf32 = float(libm.sqrtf(ctypes.c_float(f32(ef / f32(2*bs)))))
        rb32 = float(libm.sqrtf(ctypes.c_float(f32(eb / f32(2*bs)))))
        rat32 = f32(f32(rb32 / f32(rf32 + eps)) + eps)
        d32 = f32(20.0 * float(libm.log10f(ctypes.c_float(rat32))))
        D_f1 = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(D_f1), ctypes.c_float(f32(omr * d32))))
        D_df = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(d32 - D_df)), ctypes.c_float(D_df)))
        D_ma = f32(f32(r * D_ma) + f32(omr * d32))
        D_dr = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(f32(D_dr - d32)), ctypes.c_float(d32)))
        if blk in blks:
            u64 = f2u(f32(pow(10.0, max(-5.0, min(0.0, 0.5*(D64+30.0)))/20.0)*float(S_safe)))
            iv = find_exact_S_interval(full_in[st*2:(st+bs)*2], full_r[st*2:(st+bs)*2], u64)
            def d2u(Dv):
                s_db = max(f32(-5.0), min(f32(0.0), f32(0.5 * f32(Dv + 30.0))))
                return f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0)))) * float(S_safe)))
            def dist(u, iv):
                if iv is None: return 999
                if iv[0] <= u <= iv[1]: return 0
                return u - iv[1] if u > iv[1] else u - iv[0]
            print(f"  blk={blk:3d} D64={D64:+7.3f} iv_w={iv[1]-iv[0]+1 if iv else -1:2d}: f64={dist(u64,iv):+3d} | f32_f1={dist(d2u(D_f1),iv):+3d} | f32_df={dist(d2u(D_df),iv):+3d} | f32_ma={dist(d2u(D_ma),iv):+3d} | f32_dr={dist(d2u(D_dr),iv):+3d}")

check_real("LF512", ch[0][:12*512], ch[1][:12*512], lf_in, r_lf512, 512, [8, 9, 10, 11])
check_real("LF256", ch[0][:25*256], ch[1][:25*256], lf_in, r_lf256, 256, list(range(17, 25)))
check_real("HF512", ch[2][:205*512], ch[3][:205*512], hf_in, r_hf512, 512, list(range(187, 203)))
