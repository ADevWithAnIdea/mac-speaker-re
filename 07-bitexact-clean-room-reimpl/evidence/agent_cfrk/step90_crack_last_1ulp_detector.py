"""Step 90: Exhaustive grid search over exact float32 libm/Accelerate detector formulas
to hit 0 / 16 on steady-state sweep AND 0 ULP on LF512, LF256, HF512, DC64!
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
acc.vDSP_rmsqv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
acc.vDSP_vdbcon.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_uint]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for fn in ["expf", "expm1f", "log10f", "logf", "log2f", "sqrtf", "exp2f", "__exp10f"]:
    try:
        f = getattr(libm, fn)
        f.argtypes = [ctypes.c_float]; f.restype = ctypes.c_float
    except AttributeError:
        pass
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float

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

# Also load our 3-tier LsmBiquad via libstage09 or implement it in python? Let's load libstage10a or write a tiny C helper!
# First test vDSP_biquad vs vDSP_biquadD vs TDF-II f64 vs 3-tier biquad!
def get_vdsp_biquad(L_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_arr); ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def get_tdf2_f32_fma(L_arr):
    y = array.array("f", L_arr)
    for s in range(3):
        b0, b1, b2, a1, a2 = [f32(c) for c in secs[s*5:(s+1)*5]]
        z1 = z2 = f32(0.0)
        for i in range(len(y)):
            x = y[i]
            o = float(libm.fmaf(ctypes.c_float(b0), ctypes.c_float(x), ctypes.c_float(z1)))
            t = float(libm.fmaf(ctypes.c_float(b1), ctypes.c_float(x), ctypes.c_float(z2)))
            z1 = float(libm.fmaf(ctypes.c_float(-a1), ctypes.c_float(o), ctypes.c_float(t)))
            z2 = float(libm.fmaf(ctypes.c_float(b2), ctypes.c_float(x), ctypes.c_float(f32(-a2 * o))))
            y[i] = o
    return y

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
    return (min(hits), max(hits)) if hits else None

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
c9 = oracle.read_f32(cap_dir / "08_Tone3.f32")
ch = oracle.deinterleave(c9, 4)
lf_in = oracle.interleave([ch[0], ch[1]])
hf_in = oracle.interleave([ch[2], ch[3]])
r_lf512 = oracle.run_box("ControlFreakLF", lf_in[:12*512*2], 2, block_size=512, overrides=ov_sat)
r_lf256 = oracle.run_box("ControlFreakLF", lf_in[:25*256*2], 2, block_size=256, overrides=ov_sat)
r_hf512 = oracle.run_box("ControlFreakHF", hf_in[:205*512*2], 2, block_size=512, overrides=ov_hf)

# Precompute refs
def collect_refs(L, R, full_in, full_r, bs, blks):
    yaL = get_vdsp_biquad(L); yaR = get_vdsp_biquad(R)
    r = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
    D = 0.0; refs = {}
    for blk in range(max(blks)+1):
        st = blk*bs
        rf = math.sqrt(sum(L[i]*L[i]+R[i]*R[i] for i in range(st, st+bs))/(2*bs))
        rb = math.sqrt(sum(yaL[i]*yaL[i]+yaR[i]*yaR[i] for i in range(st, st+bs))/(2*bs))
        D = r*D + (1-r)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
        if blk in blks:
            u0 = f2u(f32(pow(10.0, max(-5.0, min(0.0, 0.5*(D+30.0)))/20.0)*float(S_safe)))
            refs[blk] = find_exact_S(full_in[st*2:(st+bs)*2], full_r[st*2:(st+bs)*2], u0)
    return refs

refs_l5 = collect_refs(ch[0][:12*512], ch[1][:12*512], lf_in, r_lf512, 512, [8,9,10,11])
refs_l2 = collect_refs(ch[0][:25*256], ch[1][:25*256], lf_in, r_lf256, 256, list(range(17,25)))
refs_h5 = collect_refs(ch[2][:205*512], ch[3][:205*512], hf_in, r_hf512, 512, list(range(187,203)))

# Precompute both vDSP_biquad and scalar TDF-II f32 FMA outputs
bq_cache = {}
for tag, L, R in [
    ("l5", ch[0][:12*512], ch[1][:12*512]),
    ("l2", ch[0][:25*256], ch[1][:25*256]),
    ("h5", ch[2][:205*512], ch[3][:205*512]),
]:
    bq_cache[(tag, "vdsp")] = (get_vdsp_biquad(L), get_vdsp_biquad(R))
    bq_cache[(tag, "tdf2")] = (get_tdf2_f32_fma(L), get_tdf2_f32_fma(R))

def svesq(arr, st, n):
    sub = array.array("f", arr[st:st+n])
    out = ctypes.c_float(0.0)
    acc.vDSP_svesq(as_f32_ptr(sub), 1, ctypes.byref(out), n)
    return out.value

# Precompute block RMS for each (tag, bq_kind, rms_kind)
rms_cache = {}
for tag, L, R, bs, nblks in [
    ("l5", ch[0][:12*512], ch[1][:12*512], 512, 12),
    ("l2", ch[0][:25*256], ch[1][:25*256], 256, 25),
    ("h5", ch[2][:205*512], ch[3][:205*512], 512, 205),
]:
    for bqk in ["vdsp", "tdf2"]:
        yaL, yaR = bq_cache[(tag, bqk)]
        for rmsk in ["svesq_f32", "scalar_f32", "scalar_f64"]:
            rfs, rbs = [], []
            for blk in range(nblks):
                st = blk*bs
                if rmsk == "svesq_f32":
                    ef = f32(svesq(L, st, bs) + svesq(R, st, bs))
                    eb = f32(svesq(yaL, st, bs) + svesq(yaR, st, bs))
                    rfs.append(float(libm.sqrtf(ctypes.c_float(f32(ef / f32(2*bs))))))
                    rbs.append(float(libm.sqrtf(ctypes.c_float(f32(eb / f32(2*bs))))))
                elif rmsk == "scalar_f32":
                    ef = f32(0.0); eb = f32(0.0)
                    for i in range(st, st+bs):
                        ef = float(libm.fmaf(ctypes.c_float(L[i]), ctypes.c_float(L[i]), ctypes.c_float(ef)))
                        ef = float(libm.fmaf(ctypes.c_float(R[i]), ctypes.c_float(R[i]), ctypes.c_float(ef)))
                        eb = float(libm.fmaf(ctypes.c_float(yaL[i]), ctypes.c_float(yaL[i]), ctypes.c_float(eb)))
                        eb = float(libm.fmaf(ctypes.c_float(yaR[i]), ctypes.c_float(yaR[i]), ctypes.c_float(eb)))
                    rfs.append(float(libm.sqrtf(ctypes.c_float(f32(ef / f32(2*bs))))))
                    rbs.append(float(libm.sqrtf(ctypes.c_float(f32(eb / f32(2*bs))))))
                else:
                    ef = sum(L[i]*L[i]+R[i]*R[i] for i in range(st, st+bs))
                    eb = sum(yaL[i]*yaL[i]+yaR[i]*yaR[i] for i in range(st, st+bs))
                    rfs.append(f32(math.sqrt(ef/(2*bs))))
                    rbs.append(f32(math.sqrt(eb/(2*bs))))
            rms_cache[(tag, bqk, rmsk)] = (rfs, rbs)

def eval_combo(bqk, rmsk, logk, smoothk, powk, s_safe_k):
    eps = f32(1e-6)
    tot_err = 0; max_err = 0; detail = {}
    for tag, bs, refs in [("l5", 512, refs_l5), ("l2", 256, refs_l2), ("h5", 512, refs_h5)]:
        rfs, rbs = rms_cache[(tag, bqk, rmsk)]
        r = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
        omr = f32(1.0 - r)
        D = f32(0.0)
        errs = []
        for blk in range(max(refs)+1):
            rf = rfs[blk]; rb = rbs[blk]
            rat = f32(f32(rb / f32(rf + eps)) + eps)
            if logk == "log10f":
                d = f32(20.0 * float(libm.log10f(ctypes.c_float(rat))))
            elif logk == "logf":
                d = f32(f32(20.0 / math.log(10.0)) * float(libm.logf(ctypes.c_float(rat))))
            elif logk == "log2f":
                d = f32(f32(20.0 * math.log10(2.0)) * float(libm.log2f(ctypes.c_float(rat))))
            elif logk == "vdbcon":
                in1 = (ctypes.c_float * 1)(rat)
                ref1 = ctypes.c_float(1.0)
                out1 = (ctypes.c_float * 1)(0.0)
                acc.vDSP_vdbcon(in1, 1, ctypes.byref(ref1), out1, 1, 1, 1)
                d = out1[0]
            elif logk == "log10_d":
                d = f32(20.0 * math.log10(rat))
            if smoothk == "df_fma":
                D = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(d - D)), ctypes.c_float(D)))
            elif smoothk == "df_add":
                D = f32(D + f32(omr * f32(d - D)))
            elif smoothk == "fma1":
                D = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(D), ctypes.c_float(f32(omr * d))))
            elif smoothk == "fma2":
                D = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(d), ctypes.c_float(f32(r * D))))
            elif smoothk == "d_sub_rf":
                D = float(libm.fmaf(ctypes.c_float(r), ctypes.c_float(f32(D - d)), ctypes.c_float(d)))
            elif smoothk == "f64_D":
                D = r * D + (1.0 - r) * d

            if blk in refs:
                if smoothk == "f64_D":
                    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
                else:
                    s_db = max(f32(-5.0), min(f32(0.0), f32(0.5 * f32(D + 30.0))))
                if powk == "powf":
                    sd = float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0))))
                elif powk == "powf_005":
                    sd = float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db * f32(0.05)))))
                elif powk == "exp10f":
                    sd = float(libm.__exp10f(ctypes.c_float(f32(s_db / 20.0))))
                elif powk == "exp10f_005":
                    sd = float(libm.__exp10f(ctypes.c_float(f32(s_db * f32(0.05)))))
                elif powk == "expf":
                    sd = float(libm.expf(ctypes.c_float(f32(s_db * f32(math.log(10.0)/20.0)))))
                elif powk == "exp2f":
                    sd = float(libm.exp2f(ctypes.c_float(f32(s_db * f32(math.log2(10.0)/20.0)))))
                elif powk == "pow_d":
                    sd = pow(10.0, s_db / 20.0)
                if s_safe_k == "mul_f32":
                    sv = f32(f32(sd) * float(S_safe))
                elif s_safe_k == "mul_f64":
                    sv = f32(sd * (1.0 + float(eps)))
                elif s_safe_k == "fma_eps":
                    sv = float(libm.fmaf(ctypes.c_float(sd), ctypes.c_float(eps), ctypes.c_float(sd)))
                u = f2u(sv); iv = refs[blk]
                e = 0 if iv[0] <= u <= iv[1] else (u - iv[1] if u > iv[1] else u - iv[0])
                errs.append(e)
                tot_err += abs(e); max_err = max(max_err, abs(e))
        detail[tag] = errs
    return tot_err, max_err, detail

results = []
for bqk in ["vdsp", "tdf2"]:
    for rmsk in ["svesq_f32", "scalar_f32", "scalar_f64"]:
        for logk in ["log10f", "logf", "log2f", "vdbcon", "log10_d"]:
            for smoothk in ["df_fma", "fma1", "d_sub_rf", "f64_D"]:
                for powk in ["powf", "powf_005", "exp10f", "exp10f_005", "expf", "exp2f", "pow_d"]:
                    for sk in ["mul_f32", "mul_f64", "fma_eps"]:
                        tot, mx, det = eval_combo(bqk, rmsk, logk, smoothk, powk, sk)
                        results.append((tot, mx, bqk, rmsk, logk, smoothk, powk, sk, det))

results.sort(key=lambda x: (x[0], x[1]))
print("TOP 20 COMBINATIONS (out of", len(results), "):")
for r in results[:20]:
    tot, mx, bqk, rmsk, logk, smoothk, powk, sk, det = r
    print(f"  tot={tot:2d} max={mx:2d} | {bqk:4s} {rmsk:10s} {logk:7s} {smoothk:8s} {powk:10s} {sk:7s} | L5={det['l5']} L2={det['l2']} H5={det['h5'][:8]}")
