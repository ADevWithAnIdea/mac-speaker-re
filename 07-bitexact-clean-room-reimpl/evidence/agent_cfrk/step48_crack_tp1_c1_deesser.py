"""Step 48:
1) Pin all 24 TruePeak taps to EXACT 0-ULP float32 hex via low-pk (a=1.0, b=0.25) interval
   intersection, and verify LF lim_only TP=1!
2) Test c1 scale-invariance (2^-30, 2^-25, 2^-20, 2^-15) + bs=1 vs bs=512 + 07_Comp's
   exact Flavor-1 formula (c1=0x3f818043, c3=0x3e1d1a80, clamp ±2.96504f)!
3) Test DeEsser Q_pole 3-point matching with vDSP_biquad & scalar TDF-II / DF-II on flavor=0!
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
# 1. PIN ALL 24 TRUE-PEAK TAPS TO EXACT FLOAT32 BITS (pk ≈ 1.15!)
# =========================================================================
print("=== 1. EXACT 0-ULP TRUE-PEAK TAP EXTRACTION (pk ≈ 1.1..1.4) ===")
T0 = u2f(0x3f7fffd9)
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]

def measure_pk_interval(imp_list):
    """Returns exact [pk_lo, pk_hi] bracket from exact g_inst = f32(T0 / pk)."""
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    for off, val in imp_list:
        s[(t0 + off) * 2] = float(val)
    # Readout carrier = 0.5 at t in [t0+20 .. t0+55] (well below T0 = 1.0!)
    for t in range(t0 + 20, t0 + 56):
        s[t * 2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    # Because carrier = 0.5 (exact power of 2), r[i*2] * 2.0 is EXACT g_sm[i]!
    gs = [f32(r[i * 2] * 2.0) for i in range(t0 + 44, t0 + 60)]
    g_exact = min(gs)
    # Exact IEEE-754 float32 rounding bracket for g_exact = round_f32(T0 / pk):
    # g_lo = 0.5*(prev_f32(g_exact) + g_exact), g_hi = 0.5*(g_exact + next_f32(g_exact))
    u = f2u(g_exact)
    g_lo = 0.5 * (u2f(u - 1) + g_exact)
    g_hi = 0.5 * (g_exact + u2f(u + 1))
    return (T0 / g_hi, T0 / g_lo, T0 / g_exact)

# Anchor for phase 1/8 (i = t0+6): (0: 1.0, 1: 0.25) -> pk_18 ≈ 1.0523 + 0.0372 = 1.0895
# (phase 7/8 = 1.0523 - 0.0277 = 1.0246; phase 3/8 = 0.844 + 0.126 = 0.970; raw = 1.0)
# Wait: if we perturb off=k with eps in [-0.75, +0.75], raw |eps| <= 0.75 < 1.0895!
# Even better: first measure base pk0 accurately with a = 1.0, b = 0.25!
lo0, hi0, pk0 = measure_pk_interval([(0, 1.0), (1, 0.25)])
print(f"  p18 base (1.0, 0.25): pk in [{lo0:.10f}, {hi0:.10f}] (width={hi0-lo0:.2e})")

# Extract p18[k+5] for k=-5..+6 using multiple exact binary epsilons (safe from raw/other-phase beats)!
p18_opt = []
for idx, k in enumerate(range(-5, 7)):
    if k == 0:
        # Use single impulse a=1.0, 1.25, 1.5, 1.75 (phase 1/8 = 7/8 = a * h[0] EXACTLY!)
        h_lo, h_hi = -1e9, 1e9
        for a in [1.0, 1.0625, 1.125, 1.1875, 1.25, 1.375, 1.5]:
            lo, hi, _ = measure_pk_interval([(0, a)])
            h_lo = max(h_lo, lo / a); h_hi = min(h_hi, hi / a)
        h_mid = 0.5 * (h_lo + h_hi)
        p18_opt.append((h_mid, h_lo, h_hi))
    else:
        # Use base (1.0 at 0, 0.25 at 1) + eps at k!
        # Keep eps in range where phase 1/8 strictly dominates and pk > 1.02!
        eps_list = [-0.75, -0.625, -0.5, -0.375, 0.375, 0.5, 0.625, 0.75] if k != 1 else [0.125, 0.25, 0.375, 0.5, 0.625, 0.75]
        # Fit slope h[k] from (pk(eps) - pk(-eps)) / (2*eps) or pair differences!
        obs = []
        for e in eps_list:
            base = {0: 1.0, 1: 0.25}
            base[k] = base.get(k, 0.0) + e
            lo, hi, mid = measure_pk_interval(list(base.items()))
            obs.append((e, lo, hi, mid))
        # Intersect all pairwise bounds (hi_j - lo_i)/(e_j - e_i) >= h >= (lo_j - hi_i)/(e_j - e_i)!
        h_lo, h_hi = -1e9, 1e9
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                ei, loi, hii, _ = obs[i]
                ej, loj, hij, _ = obs[j]
                de = ej - ei
                if de > 0.2:
                    h_lo = max(h_lo, (loj - hii) / de)
                    h_hi = min(h_hi, (hij - loi) / de)
        h_mid = 0.5 * (h_lo + h_hi)
        p18_opt.append((h_mid, h_lo, h_hi))

p18_f32 = [f32(v[0]) for v in p18_opt]
print(f"  p18 exact extraction (sum = {sum(p18_f32):.10f}, exact DC = 1.0841481214):")
for idx, (hm, hl, hh) in enumerate(p18_opt):
    n_f32 = f2u(f32(hh)) - f2u(f32(hl)) if hm >= 0 else f2u(f32(hl)) - f2u(f32(hh))
    print(f"    p18[{idx:2d}]: {hm:+.10f}  width={hh-hl:.2e} (~{abs(n_f32)} f32s)  hex={hex(f2u(f32(hm)))}")

# TEST p18_f32 IMMEDIATELY ON LF ACTIVE SLICE (blk 2)!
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
    array.array("f", [f32(p18_f32[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])      for m in range(12)]),
    array.array("f", [f32(p18_f32[m])      for m in range(12)]),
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
    print(f"  TP1_opt ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# =========================================================================
# 2. CHECK c1 SCALE-INVARIANCE & 07_Comp FORMULA (c1=0x3f818043, c3=0x3e1d1a80)!
# =========================================================================
print("\n=== 2. CHECK c1 SCALE-INVARIANCE + 07_Comp FLAVOR-1 FORMULA ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# Check base=0.9000 at 2^-30, 2^-25, 2^-20, 2^-15 (and bs=1 vs bs=512)!
for exp_k in [-30, -25, -20, -15]:
    bu = f2u(f32(0.9 * (2.0**exp_k)))
    s = array.array("f", [0.0]*(512*2))
    for m in range(512):
        x = u2f(bu + m)
        s[m*2] = x; s[m*2+1] = x
    o512 = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
    d_c1 = sum(1 for m in range(512) if f2u(f32(u2f(0x3f818043) * u2f(bu + m))) != f2u(o512[m*2]))
    d_64 = sum(1 for m in range(512) if f2u(f32(1.0117267482 * u2f(bu + m))) != f2u(o512[m*2]))
    x0 = u2f(bu); y0 = o512[0]
    print(f"  base=0.9 @ 2^{exp_k:3d}: y0/x0={y0/x0:.10f}, y0={hex(f2u(y0))}, d_0x3f818043={d_c1:3d}, d_f64={d_64:3d}")

# Check bs=1 vs bs=512 on base=0.9884 @ 2^-20 (first 160 samples)!
bu = f2u(f32(0.9884 * (2.0**-20)))
s = array.array("f", [0.0]*(512*2))
for m in range(512):
    x = u2f(bu + m)
    s[m*2] = x; s[m*2+1] = x
o512 = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
o1   = oracle.run_box("ControlFreakLF", s[:320], 2, block_size=1, overrides=ov_sat)
print(f"  base=0.9884 @ 2^-20 bs=512 vs bs=1 (first 160): {oracle.fmt_cmp('', oracle.compare_f32(o512[:320], o1))}")
# Print m=138..146 for bs=1!
for m in range(138, 146):
    x = u2f(bu + m); y1 = o1[m*2]; y5 = o512[m*2]
    print(f"    m={m}: bs1={hex(f2u(y1))}  bs512={hex(f2u(y5))}  f32(c1*x)={hex(f2u(f32(u2f(0x3f818043)*x)))}")

# Test 07_Comp's exact formula on full-scale sweep x in [-3.5, +3.5] (1024 points)!
# Note: set max_sat_db = 20.0 so S = 1.0 (as long as blk_pk <= 10.0)!
# Wait: on a block with peak 3.5, is det_D still >= -30 dB? Put 1024 samples of 10 kHz? NO, just put 1 block of 512!
# In block 0, det_D starts at 0.0 -> after 1 block of 512 samples, even if d_blk = -120, det_D = -12.1 -> s_db = 0 -> S = 1.0!!
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
ref_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)
c1_comp = u2f(0x3f818043)
for c3_hex in [0x3e1d1a80, 0x3e1d1a81, 0x3e1d1a84, 0x3e1d1a85]:
    c3_t = u2f(c3_hex)
    for use_fma in [False, True]:
        pred_fs = array.array("f", [0.0]*(512*2))
        for i, x in enumerate(xs_fs):
            xc = max(-2.96504, min(2.96504, float(x)))
            xc = f32(xc)
            x2 = f32(xc * xc)
            if use_fma:
                y = f32(xc * f32(-float(c3_t)*float(x2) + float(c1_comp)))
            else:
                y = f32(xc * f32(c1_comp - f32(c3_t * x2)))
            pred_fs[i*2] = y; pred_fs[i*2+1] = y
        print(f"  Full-scale [-3.5,3.5] c3={hex(c3_hex)} fma={int(use_fma)}: {oracle.fmt_cmp('', oracle.compare_f32(ref_fs, pred_fs))}")

# =========================================================================
# 3. TEST DE-ESSER Q_pole WITH vDSP_biquad & SCALAR TDF-II ON flavor=0!
# =========================================================================
print("\n=== 3. DE-ESSER Q_pole WITH vDSP_biquad & SCALAR TDF-II ===")
imp = array.array("f", [0.0]*(512*2))
imp[0] = 0.5; imp[1] = 0.5
ov_de_f0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0)]
ref_de0 = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_de_f0)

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

def bq_tdf2(c, x, use_fma=True):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    z1 = 0.0; z2 = 0.0; y = []
    for xi in x:
        if use_fma:
            o = f32(float(b0)*float(xi) + float(z1))
            z1 = f32(-float(a1)*float(o) + float(f32(float(b1)*float(xi) + float(z2))))
            z2 = f32(float(b2)*float(xi) + float(f32(-a2*o)))
        else:
            o = f32(f32(b0*xi) + z1)
            z1 = f32(f32(f32(b1*xi) - f32(a1*o)) + z2)
            z2 = f32(f32(b2*xi) - f32(a2*o))
        y.append(o)
    return y

def bq_df1(c, x):
    b0, b1, b2, a1, a2 = [f32(v) for v in c]
    x1 = x2 = y1 = y2 = 0.0; y = []
    for xi in x:
        o = f32(f32(f32(f32(b0*xi) + f32(b1*x1)) + f32(b2*x2)) - f32(a1*y1) - f32(a2*y2))
        x2 = x1; x1 = xi; y2 = y1; y1 = o
        y.append(o)
    return y

def bq_df2_vdsp(c, x):
    # vDSP_biquad uses DF-II in float32 (coeffs in double cast to float or internal float)!
    import ctypes
    coeffs = (ctypes.c_double * 5)(*c)
    delay = (ctypes.c_float * 4)(0, 0, 0, 0)
    xa = array.array("f", x); ya = array.array("f", [0.0]*len(x))
    prim.mac_biquad_f32(coeffs, 1, delay, as_f32_ptr(xa), as_f32_ptr(ya), len(x))
    return list(ya)

x_in = [0.5] + [0.0]*15
print("  Oracle f0..5: " + ", ".join(f"{ref_de0[i*2]:+.3e}" for i in range(6)))
for label, (b0, b1, b2, a1, a2) in [
    ("Q_pole_f64", qpole_3pt(10000.0, 1.0, 12.0, False)),
    ("Q_pole_f32", qpole_3pt(10000.0, 1.0, 12.0, True)),
]:
    bp = (1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0)
    bb = (b0, b1, b2, a1, a2)
    for rname, fn in [
        ("tdf2_fma", lambda c, x: bq_tdf2(c, x, True)),
        ("tdf2_no",  lambda c, x: bq_tdf2(c, x, False)),
        ("df1",      bq_df1),
        ("vdsp_f64", bq_df2_vdsp),
        ("vdsp_f32", lambda c, x: bq_df2_vdsp([float(f32(v)) for v in c], x)),
    ]:
        out = fn(bb, fn(bp, x_in))
        d = sum(1 for i in range(16) if f2u(out[i]) != f2u(ref_de0[i*2]))
        print(f"  {label} {rname:8s} (diffs={d:2d}/16) f0..5: " + ", ".join(f"{out[i]:+.3e}" for i in range(6)))
