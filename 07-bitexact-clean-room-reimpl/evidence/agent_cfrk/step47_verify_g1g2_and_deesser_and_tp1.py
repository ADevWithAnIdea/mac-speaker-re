"""Step 47:
1) TEST y = f32(f32(x * g1) * g2) with g1 ≈ 0x3f81804b, g2 = 0x3f7ffff0 on ALL 512 random floats + ALL bases!
2) Finish DeEsser Q_pole 3-point matching test on flavor=0 impulse AND HF sat_only os=0 de=12!
3) Debug why TP1 stage09_K had 145 diffs while step45_ex had 447 diffs — find EXACT 0-ULP TP1!
"""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. TEST g1 * g2 HYPOTHESIS FOR c1 (0/512 ON ALL BASES & RANDOM FLOATS?!)
# =========================================================================
print("=== 1. TEST TWO-MULTIPLY c1 = (x * g1) * g2 ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# Gather test vectors: random [0.5, 1.0]*2^-30, base=0.9000, base=0.9884, base=1.0000
rng = random.Random(123)
xs_rand = [f32(rng.uniform(0.5, 1.0) * 2.0**-30) for _ in range(512)]
sig_r = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_rand): sig_r[i*2] = x; sig_r[i*2+1] = x
ref_r = oracle.run_box("ControlFreakLF", sig_r, 2, block_size=512, overrides=ov_sat)

tests = [("rand_2^-30", xs_rand, [ref_r[i*2] for i in range(512)])]
for bv in [0.5, 0.9, 0.9884, 1.0]:
    bu = f2u(f32(bv * 2.0**-20))
    xs = [u2f(bu + m) for m in range(512)]
    s = array.array("f", [0.0]*(512*2))
    for i, x in enumerate(xs): s[i*2] = x; s[i*2+1] = x
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
    tests.append((f"base_{bv}", xs, [r[i*2] for i in range(512)]))

# Grid search g1 around 0x3f81804b (±8) and g2 around 0x3f7ffff0 (±8)!
best = (999999, 0, 0)
for dg2 in range(-8, 9):
    g2 = u2f(0x3f7ffff0 + dg2)
    for dg1 in range(-8, 9):
        g1 = u2f(0x3f81804b + dg1)
        tot = 0
        for _, xs, ys in tests:
            for x, y in zip(xs, ys):
                if f2u(f32(f32(x * g1) * g2)) != f2u(y):
                    tot += 1
        if tot < best[0]:
            best = (tot, f2u(g1), f2u(g2))
print(f"  Best (x * g1) * g2: total_diffs={best[0]}/{512*len(tests)}, g1={hex(best[1])} ({u2f(best[1]):.10f}), g2={hex(best[2])} ({u2f(best[2]):.10f})")
g1_b, g2_b = u2f(best[1]), u2f(best[2])
for name, xs, ys in tests:
    d = sum(1 for x, y in zip(xs, ys) if f2u(f32(f32(x * g1_b) * g2_b)) != f2u(y))
    print(f"    {name:12s}: diffs={d}/512")

# Also check if g2 is actually DIVIDE by inv_g2, or g1*g2 at 2^-10!
bu10 = f2u(f32(0.9884 * 2.0**-10))
xs10 = [u2f(bu10 + m) for m in range(512)]
s10 = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs10): s10[i*2] = x; s10[i*2+1] = x
r10 = oracle.run_box("ControlFreakLF", s10, 2, block_size=512, overrides=ov_sat)
d10 = sum(1 for i, x in enumerate(xs10) if f2u(f32(f32(x * g1_b) * g2_b)) != f2u(r10[i*2]))
print(f"    base_0.9884 @ 2^-10: diffs={d10}/512")
# Also check division x * g1 / d2!
for dd2 in range(-8, 9):
    d2 = u2f(0x3f800008 + dd2)
    for dg1 in range(-8, 9):
        g1 = u2f(0x3f81804b + dg1)
        tot = sum(1 for _, xs, ys in tests for x, y in zip(xs, ys) if f2u(f32(f32(x * g1) / d2)) != f2u(y))
        if tot <= best[0]:
            print(f"  (x * g1) / d2: total_diffs={tot}/{512*len(tests)}, g1={hex(f2u(g1))} ({g1:.10f}), d2={hex(f2u(d2))} ({d2:.10f})")

# =========================================================================
# 2. DE-ESSER Q_pole 3-POINT MATCHING ON flavor=0 IMPULSE & HF sat_only os=0 de=12
# =========================================================================
print("\n=== 2. DE-ESSER Q_pole 3-POINT MATCHING ===")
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
print("  Oracle flavor=0, os=0, de=12 impulse=0.5 (frames 0..8):")
for i in range(9):
    print(f"    f={i:2d}: {ref_de0[i*2]:+.10e} ({hex(f2u(ref_de0[i*2]))})")

# Also check bs=1 on flavor=0, os=0, de=12!
ref_de0_bs1 = oracle.run_box("ControlFreakHF", imp[:32], 2, block_size=1, overrides=ov_de_f0)
print("  Oracle flavor=0, os=0, de=12 bs=1 impulse=0.5 (frames 0..8):")
for i in range(9):
    print(f"    f={i:2d}: {ref_de0_bs1[i*2]:+.10e} ({hex(f2u(ref_de0_bs1[i*2]))})")

def run_bq_8wide(b0, b1, b2, a1, a2, x):
    b0, b1, b2, a1, a2 = map(f32, (b0, b1, b2, a1, a2))
    H = [0.0]*8; z1 = 0.0; z2 = 0.0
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
    y = [0.0]*len(x); z1 = 0.0; z2 = 0.0
    for i in range(0, len(x), 8):
        xb = x[i:i+8]; yb = [0.0]*8
        for k in range(4):
            acc = f32(H[k]*xb[0])
            for j in range(1, k+1): acc = f32(float(H[k-j])*float(xb[j]) + float(acc))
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
    mid = run_bq_8wide(*bp, x_in)
    out = run_bq_8wide(b0, b1, b2, a1, a2, mid)
    print(f"  {label:12s} f0..5: " + ", ".join(f"{out[i]:+.3e}" for i in range(6)))

# Test Q_pole_f64 vs stage09_rec on HF sat_only os=0 de=12 (real audio 16384 frames)!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_hf = oracle.interleave([chs_in[2][:16384], chs_in[3][:16384]])
ov_hf_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12.0)]
ref_hf_de = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf_de)
ov_hf_node = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0.0)]
ref_hf_node = oracle.run_box("ControlFreakHF", in_hf, 2, block_size=512, overrides=ov_hf_node)
# Wait: compare how much DeEsser changes the signal (ref_hf_de vs ref_hf_node), AND check stage09_rec vs Q_pole!
print(f"  HF os=0: de=12 vs de=0 diff: {oracle.fmt_cmp('', oracle.compare_f32(ref_hf_de, ref_hf_node))}")

# =========================================================================
# 3. DIAGNOSE THE EXACT 145 DIFFS OF LF lim_only TP=1!
# =========================================================================
print("\n=== 3. DIAGNOSE EXACT 145 DIFFS OF LF lim_only TP=1 ===")
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# Reconstruct EXACT g_sm_ref[i] from r1[i*2] / L_sl[i-24] (and R_sl[i-24]) on blk 2 [1024..1536)!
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
phases = [
    array.array("f", [f32(TP_P18_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])      for m in range(12)]),
    array.array("f", [f32(TP_P18_K[m])      for m in range(12)]),
]
# Find WHICH frames i in [1024..1536] exceed T_eff_lf = 0.7079441547, and WHICH channel & phase wins at each!
T_eff_lf = u2f(0x3f353bd4)
padL = [0.0]*11 + list(L_sl); padR = [0.0]*11 + list(R_sl)
print("  Frames where TP > T_eff_lf (0.70794415) in blk 2:")
for i in range(1024, 1536):
    best_v = max(abs(L_sl[i]), abs(R_sl[i]))
    best_who = "raw"
    for cn, pad in [("L", padL), ("R", padR)]:
        for pn, hp in zip(["1/8", "3/8", "5/8", "7/8"], phases):
            acc = 0.0
            for m in range(12):
                acc = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc))
            if abs(acc) > best_v:
                best_v = abs(acc); best_who = f"{cn}_{pn}"
    if best_v > T_eff_lf:
        print(f"    i={i:4d} (abs={c0+i}): pk={best_v:.8f} ({best_who}), g_inst={T_eff_lf/best_v:.8f}")
