"""Step 46:
1) Crack LF lim_only TP=1 to 0 ULP: check exact T_eff at T=0 dB (TP=0 vs TP=1) and
   inspect why step45 TP1_ex had 447 diffs vs stage09's 145 diffs!
2) Crack exact c1 arithmetic: inspect base=0.9000 and base=0.9884 m=125..165 bit-by-bit!
3) Test DeEsser Q_pole 3-point matching directly on flavor=0 AND HF sat_only os=0 de=12!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. DEBUG TP1: CHECK T_eff AT T=0 dB (TP=0), AND COMPARE stage09 vs step45!
# =========================================================================
print("=== 1. DEBUG LF lim_only TP=1 ===")
# First measure exact T_eff(0 dB) with TP=0 using x=2.0!
sig2 = array.array("f", [2.0] * (512 * 2))
ov_tp0_0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0)]
ref0 = oracle.run_box("ControlFreakLF", sig2, 2, block_size=512, overrides=ov_tp0_0db)
g0 = min(ref0[i*2] / 2.0 for i in range(200, 216))
T0_meas = f32(2.0 * g0)
print(f"  TP=0, T=0 dB, x=2.0: g_min={g0:.10f} ({hex(f2u(g0))}), T_eff={T0_meas:.10f} ({hex(f2u(T0_meas))})")

# Also check T=-3 dB with TP=0 using x=2.0!
ov_tp0_m3 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, -3.0)]
refm3 = oracle.run_box("ControlFreakLF", sig2, 2, block_size=512, overrides=ov_tp0_m3)
gm3 = min(refm3[i*2] / 2.0 for i in range(200, 216))
Tm3_meas = f32(2.0 * gm3)
print(f"  TP=0, T=-3 dB, x=2.0: g_min={gm3:.10f} ({hex(f2u(gm3))}), T_eff={Tm3_meas:.10f} ({hex(f2u(Tm3_meas))})")

# Now compare TP_P18_K/TP_P38_K vs p18_ex/p38_ex on the EXACT SAME LF active slice (c0=95232..97792)!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# WAIT A SECOND! Why did stage09 have 145 diffs on the FULL file while step45 had 447 diffs on the SLICE?!
# Check BOTH stage09's TP_P18_K/TP_P38_K AND step45's p18_ex/p38_ex on THIS slice!
TP_P18_K = [
    -0.008985670,  0.016119213, -0.028807542,  0.051531776,
    -0.110726929,  1.052306354,  0.148650848, -0.064349244,
     0.035942587, -0.021273564,  0.011892073,  0.001848270
]
TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370
]
p18_ex = [
    -0.0089848845, 0.0161212779, -0.0288041952, 0.0515323298,
    -0.1107278224, 1.0523038519,  0.1486487486, -0.0643473373,
     0.0359399626, -0.0212733502, 0.0118923068,  0.0018496134,
]
p38_ex = [
    -0.0204834504, 0.0358090121, -0.0630300051, 0.1099325987,
    -0.2168287182, 0.8440605999,  0.5034249275, -0.1802297931,
     0.0964546630, -0.0560262274, 0.0317129019, -0.0315791114,
]
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

for name, p18, p38 in [("stage09_K", TP_P18_K, TP_P38_K), ("step45_ex", p18_ex, p38_ex)]:
    # Check BOTH phase-orderings:
    # (A) phase 1/8 = p18[11-m], phase 3/8 = p38[11-m], phase 5/8 = p38[m], phase 7/8 = p18[m]
    # (B) reversed? No, phase 1/8 and 7/8 are mirrors of each other, so swapping them is identical!
    phases = [
        array.array("f", [f32(p18[11 - m]) for m in range(12)]),
        array.array("f", [f32(p38[11 - m]) for m in range(12)]),
        array.array("f", [f32(p38[m])      for m in range(12)]),
        array.array("f", [f32(p18[m])      for m in range(12)]),
    ]
    pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
    for ch_arr in (L_sl, R_sl):
        pad = array.array("f", [0.0]*11 + list(ch_arr))
        for hp in phases:
            for i in range(M):
                acc = 0.0
                for m in range(12):
                    acc = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc))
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
    print(f"  {name:10s}: {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")
    # Also check WHERE the diffs occur (blk 0, 1, 2, 3, 4)!
    for blk in range(M // 512):
        st = blk * 512
        sub_r = r1[st*2:(st+512)*2]; sub_p = pred[st*2:(st+512)*2]
        c = oracle.compare_f32(sub_r, sub_p)
        if c["diffs"] > 0:
            print(f"    blk {blk} [{st}..{st+512}): diffs={c['diffs']}, max_ulp={c['max_ulp']}, first_local={c['first_diff']}")

# =========================================================================
# 2. INSPECT c1 BIT-BY-BIT AT base=0.9000 AND base=0.9884!
# =========================================================================
print("\n=== 2. INSPECT c1 BIT-BY-BIT AT base=0.9000 AND base=0.9884 ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
for base_val in [0.9000, 0.9884]:
    base_u = f2u(f32(base_val * 2.0**-20))
    s_con = array.array("f", [0.0]*(512*2))
    for m in range(512):
        x = u2f(base_u + m)
        s_con[m*2] = x; s_con[m*2+1] = x
    o_con = oracle.run_box("ControlFreakLF", s_con, 2, block_size=512, overrides=ov_sat)
    print(f"  base={base_val}:")
    idxs = range(0, 12) if base_val == 0.9000 else range(132, 154)
    for m in idxs:
        x = u2f(base_u + m)
        y = o_con[m*2]
        p = f32(1.0117267482 * x)
        dy = (f2u(y) - f2u(o_con[(m-1)*2])) if m > 0 else 0
        print(f"    m={m:3d}: x={hex(f2u(x))} ({x*2**20:.8f})  y={hex(f2u(y))} ({y*2**20:.8f})  dy={dy}  y-p={f2u(y)-f2u(p):+d} ULP")

# ALSO: Sweep x = k/64 * 2^-20 for k = 32..64 (exact powers/fractions!) and print y/x and (f2u(y) - f2u(f32(1.0117267482*x)))!
print("\n  Sweep k=32..64 at x = (k/64) * 2^-20:")
s_sw = array.array("f", [0.0]*(512*2))
for k in range(32, 65):
    x = f32((k / 64.0) * 2.0**-20)
    s_sw[(k-32)*2] = x; s_sw[(k-32)*2+1] = x
o_sw = oracle.run_box("ControlFreakLF", s_sw, 2, block_size=512, overrides=ov_sat)
for k in range(32, 65):
    x = s_sw[(k-32)*2]; y = o_sw[(k-32)*2]
    p = f32(1.0117267482 * x)
    print(f"    k={k:2d}/64 ({k/64:.5f}): y/x={y/x:.10f}, y={hex(f2u(y))}, y-p={f2u(y)-f2u(p):+d} ULP")

# =========================================================================
# 3. TEST DE-ESSER Q_pole 3-POINT MATCHING ON flavor=0 AND HF sat_only os=0 de=12!
# =========================================================================
print("\n=== 3. TEST DE-ESSER Q_pole 3-POINT MATCHING ===")
from stages.stage09_cfrk import Stage09ControlFreak, _load_lib

# Compute Q_pole 3-point matching coeffs for f0=10000, Q=1, G=12 dB!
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

# Probe flavor=0, os=0, de=12 with an impulse of 0.5 at frame 0 (no clipping since |x|<=0.5!)
# Because flavor=0 is pure identity for |x|<=1, the output is EXACTLY de_post(de_pre(delta))!
# If de_pre and de_post are exact inverses in float32, the residual tail [0..15] is a UNIQUE
# quantization fingerprint of the EXACT float32 biquad coefficients!!
imp = array.array("f", [0.0]*(512*2))
imp[0] = 0.5; imp[1] = 0.5
ov_de_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0)]
ref_de0 = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_de_f0)
print("  Oracle flavor=0, os=0, de=12 impulse=0.5 (frames 0..10):")
for i in range(11):
    print(f"    f={i:2d}: {ref_de0[i*2]:+.10e} ({hex(f2u(ref_de0[i*2]))})")

# Test our 3-tier biquad cascade de_post(de_pre(imp)) with BOTH recovered coeffs and Q_pole 3pt!
def run_bq_scalar(b0, b1, b2, a1, a2, x):
    # Note: let's test 8-wide 3-tier biquad!
    b0, b1, b2, a1, a2 = map(f32, (b0, b1, b2, a1, a2))
    # Precompute H, C1, C2 in double
    H = [0.0]*8; C1 = [0.0]*8; C2 = [0.0]*8
    z1 = 0.0; z2 = 0.0
    for i in range(8):
        xi = 1.0 if i == 0 else 0.0
        o = float(b0)*xi + z1
        z1 = float(b1)*xi - float(a1)*o + z2
        z2 = float(b2)*xi - float(a2)*o
        H[i] = f32(o)
    C1d = [1.0, -float(a1)]; C2d = [0.0, 1.0]
    for i in range(2, 8):
        C1d.append(-float(a1)*C1d[-1] - float(a2)*C1d[-2])
        C2d.append(-float(a1)*C2d[-1] - float(a2)*C2d[-2])
    C1 = [f32(v) for v in C1d]; C2 = [f32(v) for v in C2d]
    y = [0.0]*len(x)
    z1 = 0.0; z2 = 0.0
    for i in range(0, len(x), 8):
        xb = x[i:i+8]
        yb = [0.0]*8
        for k in range(4):
            acc = f32(H[k]*xb[0])
            for j in range(1, k+1):
                acc = f32(float(H[k-j])*float(xb[j]) + float(acc))
            acc = f32(float(C1[k])*float(z1) + float(acc))
            acc = f32(float(C2[k])*float(z2) + float(acc))
            yb[k] = acc
        for k in range(4, 8):
            A = f32(H[k]*xb[0])
            A = f32(float(H[k-1])*float(xb[1]) + float(A))
            A = f32(float(H[k-2])*float(xb[2]) + float(A))
            A = f32(float(H[k-3])*float(xb[3]) + float(A))
            A = f32(float(C1[k])*float(z1) + float(A))
            B = f32(H[k-4]*xb[4])
            B = f32(float(C2[k])*float(z2) + float(B))
            if k >= 5: B = f32(float(H[k-5])*float(xb[5]) + float(B))
            if k >= 6: B = f32(float(H[k-6])*float(xb[6]) + float(B))
            if k >= 7: B = f32(float(H[k-7])*float(xb[7]) + float(B))
            yb[k] = f32(A + B)
        z1 = f32(-float(a1)*float(yb[7]) + float(f32(-float(a2)*float(yb[6]) + float(f32(float(b1)*float(xb[7]) + float(f32(b2*xb[6])))))))
        z2 = f32(-float(a2)*float(yb[7]) + float(f32(b2*xb[7])))
        y[i:i+8] = yb
    return y

for label, (b0, b1, b2, a1, a2) in [
    ("stage09_rec", (2.5807255342, -1.5723907720, -0.1782131431, -0.4398470926, 0.2699687118)),
    ("Q_pole_f64",  qpole_3pt(10000.0, 1.0, 12.0, False)),
    ("Q_pole_f32",  qpole_3pt(10000.0, 1.0, 12.0, True)),
]:
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    x_in = [0.5] + [0.0]*15
    mid = run_bq_scalar(*bp, x_in)
    out = run_bq_scalar(b0, b1, b2, a1, a2, mid)
    print(f"  {label:12s} f0..5: " + ", ".join(f"{out[i]:+.3e}" for i in range(6)))
    print(f"    diff vs oracle f0..5: " + ", ".join(f"{out[i]-ref_de0[i*2]:+.3e}" for i in range(6)))
