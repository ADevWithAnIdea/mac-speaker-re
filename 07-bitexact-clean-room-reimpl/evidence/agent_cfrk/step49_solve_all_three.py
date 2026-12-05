"""Step 49:
1) Safe-eps exact extraction of all 12 p18 taps -> test LF lim_only TP=1 toward 0 ULP!
2) Probe Flavor 0,1,2,3,4 at base=0.9 & base=0.9884 @ 2^-20 + inspect Flavor 1 at x in [-3.5, +3.5]!
3) Test DeEsser Q_pole with Accelerate vDSP_biquad directly via ctypes on flavor=0 impulse!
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

# =========================================================================
# 1. SAFE-EPS EXACT EXTRACTION OF p18[0..11] -> TEST LF lim_only TP=1!
# =========================================================================
print("=== 1. SAFE-EPS EXACT EXTRACTION OF p18[0..11] ===")
T0 = u2f(0x3f7fffd9)
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]

def measure_pk_exact(imp_list):
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    for off, val in imp_list:
        s[(t0 + off) * 2] = float(val)
    for t in range(t0 + 20, t0 + 56):
        s[t * 2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    gs = [f32(r[i * 2] * 2.0) for i in range(t0 + 44, t0 + 60)]
    g_exact = min(gs)
    return T0 / float(g_exact)

# Anchor: (0: 1.0, 1: 0.25) -> phase 1/8 = 1.0894664, phase 7/8 = 1.0246, phase 3/8 = 0.9699.
# Margin to next phase is 0.0648!
# Choose safe eps per tap so phase 1/8 ALWAYS dominates by > 0.02!
# Even better: use anchor (0: 1.0, 1: 0.375) -> phase 1/8 = 1.1080, phase 7/8 = 1.0108, phase 3/8 = 1.0328 (margin 0.075!)
# For each k != 0, use tiny safe eps where phase 1/8 strictly wins, and average over multiple eps!
p18_safe = []
for idx, k in enumerate(range(-5, 7)):
    if k == 0:
        vals = [measure_pk_exact([(0, a)]) / a for a in [1.0, 1.0625, 1.125, 1.25, 1.375, 1.5]]
        h = sum(vals) / len(vals)
        p18_safe.append(h)
    else:
        # Use safe epsilons: for k in (-2,-1,1,2) use small eps so adjacent phases never win!
        if k in (-1, 1):
            eps_list = [0.0625, 0.09375, 0.125, 0.15625]
        elif k in (-2, 2):
            eps_list = [0.125, 0.1875, 0.25, 0.3125]
        else:
            eps_list = [0.25, 0.375, 0.5, 0.625]
        hs = []
        for e in eps_list:
            bp = {0: 1.0, 1: 0.375}; bp[k] = bp.get(k, 0.0) + e
            bm = {0: 1.0, 1: 0.375}; bm[k] = bm.get(k, 0.0) - e
            pkp = measure_pk_exact(list(bp.items()))
            pkm = measure_pk_exact(list(bm.items()))
            hs.append((pkp - pkm) / (2.0 * e))
        h = sum(hs) / len(hs)
        p18_safe.append(h)
        if max(hs) - min(hs) > 1e-6:
            print(f"    WARNING k={k:2d}: spread={max(hs)-min(hs):.3e} vals={hs}")

print(f"  sum(p18_safe) = {sum(p18_safe):.10f} (exact DC = 1.0841481214, diff = {sum(p18_safe)-1.0841481214:+.3e})")
for idx, h in enumerate(p18_safe):
    print(f"    p18_safe[{idx:2d}] = {h:+.10f} ({hex(f2u(f32(h)))})")

# Test p18_safe on LF active slice!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370
]
phases = [
    array.array("f", [f32(p18_safe[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])      for m in range(12)]),
    array.array("f", [f32(p18_safe[m])      for m in range(12)]),
]
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

for conv_mode in ["vdsp", "scalar_fma", "scalar_nofma"]:
    pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
    for ch_arr in (L_sl, R_sl):
        pad = array.array("f", [0.0]*11 + list(ch_arr))
        for hp in phases:
            if conv_mode == "vdsp":
                out_p = array.array("f", [0.0]*M)
                prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
                for i in range(M):
                    a = abs(out_p[i])
                    if a > pk[i]: pk[i] = a
            elif conv_mode == "scalar_fma":
                for i in range(M):
                    acc = 0.0
                    for m in range(12):
                        acc = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc))
                    a = abs(acc)
                    if a > pk[i]: pk[i] = a
            else:
                for i in range(M):
                    acc = 0.0
                    for m in range(12):
                        acc = f32(acc + f32(hp[m] * pad[11 + i - m]))
                    a = abs(acc)
                    if a > pk[i]: pk[i] = a
    g_inst = [f32(T_eff_lf / pk[i]) if pk[i] > T_eff_lf else 1.0 for i in range(M)]
    g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
    g_in = array.array("f", [1.0]*23 + g_hold)
    g_sm = array.array("f", [0.0]*M)
    prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
    pred = array.array("f", [0.0]*(M*2))
    for blk in range(M // 512):
        st = blk * 512
        run_c = (blk < 2) or any(g_hold[st+k] < 1.0 for k in range(512)) or (blk == 3)
        for i in range(max(24, st), st + 512):
            if run_c:
                pred[i*2] = f32(L_sl[i-24] * g_sm[i])
                pred[i*2+1] = f32(R_sl[i-24] * g_sm[i])
            else:
                pred[i*2] = L_sl[i-24]
                pred[i*2+1] = R_sl[i-24]
    print(f"  TP1_safe ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# =========================================================================
# 2. PROBE FLAVORS 0,1,2,3,4 AT base=0.9 & 0.9884 + FULL-SCALE FLAVOR 1!
# =========================================================================
print("\n=== 2. FLAVORS 0..4 AT base=0.9 & 0.9884 + FULL-SCALE FLAVOR 1 ===")
bu9 = f2u(f32(0.9 * 2.0**-20))
s9 = array.array("f", [0.0]*(512*2))
for m in range(512): x = u2f(bu9 + m); s9[m*2] = x; s9[m*2+1] = x

for fl in [0, 1, 2, 3, 4]:
    ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, fl), ("ControlFreakLF", 17, 20.0)]
    o = oracle.run_box("ControlFreakLF", s9, 2, block_size=512, overrides=ov)
    print(f"  Flavor {fl} @ base=0.9*2^-20: x0={hex(f2u(s9[0]))} -> y0={hex(f2u(o[0]))} (y0/x0={o[0]/s9[0]:.10f})")

# Inspect Flavor 1 on specific x values from 0.0 to 3.5!
xs_test = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.48252, 1.5, 1.75, 2.0, 2.5, 2.9, 2.95, 2.96, 2.965, 2.96504, 2.97, 3.0, 3.5]
s_t = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_test): s_t[i*2] = f32(x); s_t[i*2+1] = f32(x)
ov1 = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
o_t = oracle.run_box("ControlFreakLF", s_t, 2, block_size=512, overrides=ov1)
print("  Flavor 1 curve x -> y (max_sat=20 dB):")
c1_c = u2f(0x3f818043); c3_c = u2f(0x3e1d1a80)
for i, x in enumerate(xs_test):
    xf = f32(x)
    xc = max(-2.96504, min(2.96504, float(xf)))
    yp = f32(f32(xc) * f32(c1_c - f32(c3_c * f32(f32(xc)*f32(xc)))))
    print(f"    x={xf:8.5f}: y_ref={o_t[i*2]:+.10f} ({hex(f2u(o_t[i*2]))})  y_comp={yp:+.10f}  diff={o_t[i*2]-yp:+.3e}")

# =========================================================================
# 3. TEST vDSP_biquad DIRECTLY VIA ACCELERATE ON DE-ESSER flavor=0 IMPULSE!
# =========================================================================
print("\n=== 3. DE-ESSER Q_pole WITH vDSP_biquad (Accelerate) ===")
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

def run_vdsp_biquad(coeffs_5, x_list):
    c = (ctypes.c_double * 5)(*coeffs_5)
    setup = acc.vDSP_biquad_CreateSetup(c, 1)
    delay = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
    xa = array.array("f", x_list)
    ya = array.array("f", [0.0]*len(x_list))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_list))
    acc.vDSP_biquad_DestroySetup(setup)
    return list(ya)

def qpole_3pt(f0, Q, gain_db, use_f32=True, fs=48000.0):
    G = f32(10.0**(gain_db/20.0)) if use_f32 else 10.0**(gain_db/20.0)
    w0 = f32(2.0 * math.pi * f0 / fs) if use_f32 else (2.0 * math.pi * f0 / fs)
    sig = f32(w0 / (2.0 * Q)) if use_f32 else (w0 / (2.0 * Q))
    disc = w0*w0 - sig*sig
    if use_f32:
        a1 = f32(-2.0 * f32(math.exp(-sig)) * f32(math.cos(f32(math.sqrt(disc)))))
        a2 = f32(math.exp(f32(-2.0 * sig)))
    else:
        a1 = -2.0 * math.exp(-sig) * math.cos(math.sqrt(disc))
        a2 = math.exp(-2.0 * sig)
    s32 = math.sqrt(3.0) / 2.0
    r1 = 1.0 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1.0 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2
    w1 = math.pi / 3.0; w2 = 2.0 * math.pi / 3.0
    d1 = w0*w0 - w1*w1; d2 = w0*w0 - w2*w2
    n1 = w0*w1*G/Q; k1 = w0*w1/Q
    n2 = w0*w2*G/Q; k2 = w0*w2/Q
    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1)
    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2)
    s0 = 1.0 + a1 + a2
    M0 = s0*s0; M1 = A1*h1_sq; M2 = A2*h2_sq
    B1 = M0 - 2.0*M1 + 2.0*M2
    B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2
    sB1 = math.sqrt(B1)
    W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2)); b2 = W - b0
    return (b0, b1, b2, a1, a2)

imp = array.array("f", [0.0]*(512*2))
imp[0] = 0.5; imp[1] = 0.5
ov_de_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0)]
ref_de0 = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_de_f0)
x_in = [0.5] + [0.0]*15
print("  Oracle      f0..6: " + ", ".join(f"{ref_de0[i*2]:+.3e}" for i in range(7)))
for label, (b0, b1, b2, a1, a2) in [
    ("Q_pole_f64", qpole_3pt(10000.0, 1.0, 12.0, False)),
    ("Q_pole_f32", qpole_3pt(10000.0, 1.0, 12.0, True)),
]:
    bp = [1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0]
    bb = [b0, b1, b2, a1, a2]
    for cast_f32 in [False, True]:
        c_p = [float(f32(v)) for v in bp] if cast_f32 else bp
        c_b = [float(f32(v)) for v in bb] if cast_f32 else bb
        out = run_vdsp_biquad(c_b, run_vdsp_biquad(c_p, x_in))
        d = sum(1 for i in range(16) if f2u(out[i]) != f2u(ref_de0[i*2]))
        print(f"  {label} vDSP(f32={int(cast_f32)}) (diffs={d:2d}/16) f0..6: " + ", ".join(f"{out[i]:+.3e}" for i in range(7)))
