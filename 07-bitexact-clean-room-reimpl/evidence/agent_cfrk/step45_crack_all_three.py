"""Step 45:
1) Exact binary extraction of all 24 TruePeak taps using exact T_eff(0 dB) = 0x3f7fffd9
   and check exact 0 ULP on LF lim_only TP=1!
2) Exact consecutive-mantissa probe of c1 across [0.5, 1.0] * 2^-20 to expose the exact ops!
3) Test Apple's 3-point magnitude matching (0, pi/3, 2*pi/3) on DeEsser!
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
# 1. TRUE-PEAK EXACT TAP EXTRACTION (using exact T_eff = 0x3f7fffd9)
# =========================================================================
print("=== 1. EXACT TRUE-PEAK TAP EXTRACTION (T=0 dB, exact T_eff=0x3f7fffd9) ===")
T0 = u2f(0x3f7fffd9)
print(f"  T0 = {T0:.10f} ({hex(f2u(T0))})")

# Probe DC gain of TruePeak at T=0 dB with x = 2.0 (exact power of 2!)
N = 512
sig_dc = array.array("f", [2.0] * (N * 2))
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
ref_dc = oracle.run_box("ControlFreakLF", sig_dc, 2, block_size=512, overrides=ov_tp0db)
# Steady state around frame 200: output = 2.0 * g_dc = 2.0 * (T0 / (2.0 * dc_gain)) = T0 / dc_gain!
# Wait: output = x[i-24] * g_sm = 2.0 * g_sm (since g_sm is constant = f32(T0 / (2.0 * dc_gain)) * sum(w_hs))
# Even better: check g_sm at frame 200..215 (all 16 values of period-16 vDSP_conv!)
gs_dc = [ref_dc[i*2] / 2.0 for i in range(200, 216)]
g_dc_min = min(gs_dc) # exact g_inst (the 4 frames where vDSP_conv adds 0 ULP!)
dc_gain_exact = T0 / g_dc_min / 2.0
print(f"  DC x=2.0: g_min={g_dc_min:.10f} ({hex(f2u(g_dc_min))}), dc_gain={dc_gain_exact:.10f}")

# Now extract ALL 24 taps (p18[k] for k=-5..+6, p38[k] for k=-5..+6) using EXACT power-of-2 anchors!
# To excite phase p at lag k:
#   Put anchor impulse of height A = 4.0 at t0 = 64 (for p18: p18[0]=1.0523 dominates!)
#   Wait: for p38 (d=5+3/8), anchor pair (4.0 at t0, 4.0 at t0+1) gives ~5.39 at phase 3/8 (dominating 1/8's ~4.80 and raw 4.0!).
#   Add probe eps = ±1.0 (or ±0.5) at t0 + k!
#   Because A=4.0 and eps=±0.5 are EXACT powers of 2, the phase output is:
#     y_+ = 4.0 * H_anchor + 0.5 * h[k]
#     y_- = 4.0 * H_anchor - 0.5 * h[k]
#   Wait: we can use BOTH +eps and -eps! And for every frame in the flat plateau [t0+30 .. t0+70],
#   we take min(g_sm) over 16 consecutive frames to get exact g_inst = f32(T0 / pk) with ZERO vDSP_conv bias!
#   Wait: check which frame holds the peak! Since the peak is a single frame, its g_inst is held for 74 frames,
#   and after 24-tap smoothing it is COMPLETELY FLAT for 50 frames [peak+24 .. peak+73]!
#   And the output at those frames is x[i-24] * g_sm[i] — we need x[i-24] != 0!
#   So put a constant tiny readout carrier c = 1.0 (Wait: 1.0 would change the TP sum!).
#   No! Put readout carrier c = 0.0625 ONLY at frames [t0+15 .. t0+40] (far enough after t0+6, i.e. >= t0+15, wait: 11 taps -> t0+15 has zero overlap with t0..t0+6? NO, t0+15..t0+40 is >= 9 frames after t0+6, and the peak is at t0+5 or t0+6, whose 12-tap window is [t0-5..t0+6] -> at frame t0+12..t0+60 the TP filter doesn't affect t0+5 at all, AND at readout time i = peak+40..peak+55, x[i-24] = x[peak+16..peak+31] which is AFTER t0+6!).
#   BRILLIANT!! Putting readout carrier x[t] = 1.0 at t in [t0+20 .. t0+55] (when peak is at t0+5):
#     - At t = t0+5 (peak frame), the TP window reads [t0-6 .. t0+5] -> ZERO overlap with t >= t0+20!
#     - At t in [t0+20 .. t0+55], raw |x|=1.0 and TP <= 1.084 << 4.2, so g_inst at t0+5 (≈0.23) is STILL the global min!
#     - At readout frames i in [t0+44 .. t0+70], x[i-24] = 1.0 EXACTLY, so ref[i*2] = g_sm[i] EXACTLY!!
#     - Taking min(ref[i*2] for i in range(t0+44, t0+60)) gives EXACT g_inst = f32(T0 / pk) TO 0 ULP!!

def measure_exact_pk(imp_list):
    """imp_list: list of (offset_from_t0, val). Returns exact peak pk via T0 / g_inst_exact."""
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    for off, val in imp_list:
        s[(t0 + off) * 2] = float(val)
    # Readout carrier = 1.0 at t in [t0+20 .. t0+55] (completely after [t0-5..t0+6])
    for t in range(t0 + 20, t0 + 56):
        s[t * 2] = 1.0
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    # Peak occurs around t0+5 or t0+6; hold plateau after 24-tap conv is [t0+30 .. t0+70].
    # Readout carrier x[i-24] = 1.0 for i in [t0+44 .. t0+79].
    # Intersection: [t0+44 .. t0+60] (16 samples -> hits exact 0-ULP phase of vDSP_conv!).
    gs = [r[i * 2] for i in range(t0 + 44, t0 + 60)]
    g_exact = min(gs)
    # Also check spread (should be 0 or 1 ULP!)
    spread = f2u(max(gs)) - f2u(min(gs))
    return T0 / float(g_exact), g_exact, spread

# Check phase 1/8 anchor: single impulse A = 8.0 at off = 0!
pk0_18, g0_18, sp0 = measure_exact_pk([(0, 8.0)])
print(f"  Phase 1/8 anchor (8.0 at 0): pk={pk0_18:.10f}, h[0]={pk0_18/8.0:.10f}, spread={sp0} ULP")

p18_ex = []
for idx, k in enumerate(range(-5, 7)):
    if k == 0:
        h = pk0_18 / 8.0
    else:
        # Use +1.0 and -1.0 at off = -k (causal: y[t0+5] = sum_{k=-5..6} p18[k+5] * x[t0 - k]?)
        # Wait: let's check sign of k! Earlier: for single impulse at t0, peak is at t0+5 where
        # phase 7/8 has x[t0] at m=5 (k=0 -> TP_P18_K[5]=1.0523) and phase 1/8 has x[t0] at m=6 (k=+1 -> TP_P18_K[5]=1.0523)!
        # WAIT: Phase 1/8 and Phase 7/8 are time-reversals of each other!
        # For a single impulse at t0, BOTH phase 7/8 (at i=t0+5) AND phase 1/8 (at i=t0+6) hit peak 8.0 * 1.0523!
        # If we add a small probe at t0 + d:
        #   - At i=t0+5 (phase 7/8): taps multiply x[t0 + 5 - m] = x[t0 - (m-5)], so x[t0+d] hits m = 5 - d (index 5 - d in TP_P18_K)
        #   - At i=t0+6 (phase 1/8): taps multiply x[t0 + 6 - m], so x[t0+d] hits m = 6 - d (index 11-(6-d) = 5 + d in TP_P18_K)!
        # Aha! That's why we MUST break the symmetry between phase 7/8 and phase 1/8 using a small secondary anchor
        # at off = +1 (+2.0)! Let's verify:
        #   At i=t0+5 (phase 7/8, causal m=0..11 = TP_P18_K[0..11]):
        #     m=5 -> x[t0] (weight +1.0523), m=4 -> x[t0+1] (weight -0.1107)
        #   At i=t0+6 (phase 1/8, causal m=0..11 = TP_P18_K[11..0]):
        #     m=6 -> x[t0] (weight +1.0523), m=5 -> x[t0+1] (weight +0.14865)!
        # YES!! Putting (8.0 at 0, 2.0 at +1) makes phase 1/8 = 8*1.0523 + 2*0.14865 = 8.716,
        # while phase 7/8 = 8*1.0523 - 2*0.1107 = 8.197, and phase 3/8 = 8*0.844 + 2*0.503 = 7.759!
        # Phase 1/8 STRICTLY DOMINATES by >0.5!
        # At i = t0+6 (phase 1/8), causal tap m multiplies x[t0+6-m], and hp[m] = TP_P18_K[11-m].
        # Setting idx = 11 - m => m = 11 - idx => x[t0 + 6 - (11 - idx)] = x[t0 + idx - 5] = x[t0 + k]!
        # Let's probe with eps = +0.5 and -0.5 at off = k!
        pass

# Cleanly extract ALL 12 taps of TP_P18_K using anchor (8.0 at 0, 2.0 at +1) -> phase 1/8 strictly dominates at i = t0+6!
# At i = t0+6, y = sum_{k=-5..6} TP_P18_K[k+5] * x[t0 + k].
# Wait: for k=0 (off=0) and k=1 (off=+1), perturb by ±0.5 around 8.0 and 2.0!
p18_ex = []
for idx, k in enumerate(range(-5, 7)):
    base = {0: 8.0, 1: 2.0}
    b_p = dict(base); b_p[k] = b_p.get(k, 0.0) + 0.5
    b_m = dict(base); b_m[k] = b_m.get(k, 0.0) - 0.5
    pk_p, _, sp_p = measure_exact_pk(list(b_p.items()))
    pk_m, _, sp_m = measure_exact_pk(list(b_m.items()))
    h = (pk_p - pk_m) / 1.0 # (0.5 - (-0.5)) = 1.0!
    p18_ex.append(h)

# Cleanly extract ALL 12 taps of TP_P38_K using anchor (8.0 at 0, 8.0 at +1) -> phase 3/8 strictly dominates at i = t0+6!
# Check:
#   phase 3/8 at i=t0+6: y = sum_{k=-5..6} TP_P38_K[k+5] * x[t0 + k] = 8*(0.84406 + 0.50343) = 10.780!
#   phase 5/8 at i=t0+5: y = sum_{k=-5..6} TP_P38_K[k+5] * x[t0 - k] -> at k=0: 0.844, at k=-1 (off=+1): -0.217 -> 5.02!
#   phase 1/8 at i=t0+6: 8*(1.0523 + 0.14865) = 9.608!
#   phase 7/8 at i=t0+6: x[t0+1] hits m=5 (1.0523), x[t0] hits m=6 (0.14865) -> 9.608!
#   phase 5/8 at i=t0+6: x[t0+1] hits m=5 (0.84406), x[t0] hits m=6 (0.50343) -> ALSO 10.780!!
# AHA!! WATCH OUT!! Because (8 at 0, 8 at +1) is SYMMETRIC between 0 and +1, phase 3/8 (i=t0+6) and phase 5/8 (i=t0+6) TIE!!
# Break the tie with (8.0 at 0, 6.0 at +1):
#   phase 3/8 at i=t0+6: 8*0.84406 + 6*0.50343 = 9.7730!
#   phase 5/8 at i=t0+6: 6*0.84406 + 8*0.50343 = 9.0918!
#   phase 1/8 at i=t0+6: 8*1.05230 + 6*0.14865 = 9.3103!
#   phase 7/8 at i=t0+6: 6*1.05230 + 8*0.14865 = 7.5030!
# YES!! (8.0 at 0, 6.0 at +1) makes phase 3/8 at i=t0+6 STRICTLY DOMINATE by >0.46!!
p38_ex = []
for idx, k in enumerate(range(-5, 7)):
    base = {0: 8.0, 1: 6.0}
    b_p = dict(base); b_p[k] = b_p.get(k, 0.0) + 0.25
    b_m = dict(base); b_m[k] = b_m.get(k, 0.0) - 0.25
    pk_p, _, sp_p = measure_exact_pk(list(b_p.items()))
    pk_m, _, sp_m = measure_exact_pk(list(b_m.items()))
    h = (pk_p - pk_m) / 0.5
    p38_ex.append(h)

print(f"  sum(p18_ex) = {sum(p18_ex):.10f} (vs dc_gain_exact = {dc_gain_exact:.10f}, diff = {sum(p18_ex)-dc_gain_exact:+.3e})")
print(f"  sum(p38_ex) = {sum(p38_ex):.10f} (vs dc_gain_exact = {dc_gain_exact:.10f}, diff = {sum(p38_ex)-dc_gain_exact:+.3e})")
for idx in range(12):
    print(f"    idx={idx:2d}: p18={p18_ex[idx]:+.10f} ({hex(f2u(f32(p18_ex[idx])))}),  p38={p38_ex[idx]:+.10f} ({hex(f2u(f32(p38_ex[idx])))})")

# TEST THESE EXACT TAPS ON LF ACTIVE SLICE!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

phases = [
    array.array("f", [f32(p18_ex[11 - m]) for m in range(12)]),
    array.array("f", [f32(p38_ex[11 - m]) for m in range(12)]),
    array.array("f", [f32(p38_ex[m])      for m in range(12)]),
    array.array("f", [f32(p18_ex[m])      for m in range(12)]),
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
    print(f"  TP1_ex ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# =========================================================================
# 2. EXPOSE EXACT c1 ARITHMETIC ACROSS MANTISSA [0.5, 1.0]
# =========================================================================
print("\n=== 2. EXACT c1 ARITHMETIC ACROSS MANTISSA [0.5, 1.0] ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
for base_val in [0.5, 0.6, 0.7, 0.8, 0.9, 0.9884, 1.0]:
    base_u = f2u(f32(base_val * 2.0**-20))
    s_con = array.array("f", [0.0]*(512*2))
    for m in range(512):
        x = u2f(base_u + m)
        s_con[m*2] = x; s_con[m*2+1] = x
    o_con = oracle.run_box("ControlFreakLF", s_con, 2, block_size=512, overrides=ov_sat)
    # Find effective slope (o_con[m] - o_con[0]) / (x[m] - x[0]) and exact ratio y[0]/x[0], and Sturmian jumps!
    jumps = [m for m in range(1, 512) if f2u(o_con[m*2]) - f2u(o_con[(m-1)*2]) != 1]
    jump_vals = [f2u(o_con[m*2]) - f2u(o_con[(m-1)*2]) for m in jumps]
    # Also compare vs f32(c_try * x) for c_try = 1.0117267370 (0x3f818043) and 1.0117267482
    d_f32 = sum(1 for m in range(512) if f2u(f32(u2f(0x3f818043) * u2f(base_u + m))) != f2u(o_con[m*2]))
    d_f64 = sum(1 for m in range(512) if f2u(f32(1.0117267482 * u2f(base_u + m))) != f2u(o_con[m*2]))
    r0 = o_con[0] / u2f(base_u)
    print(f"  base={base_val:.4f}: y0/x0={r0:.10f}, d_f32(0x3f818043)={d_f32:3d}, d_f64(1.0117267482)={d_f64:3d}, jumps[:8]={list(zip(jumps[:8], jump_vals[:8]))}")

# =========================================================================
# 3. TEST APPLE'S 3-POINT MAGNITUDE MATCHING (0, pi/3, 2pi/3) ON DE-ESSER
# =========================================================================
print("\n=== 3. DE-ESSER 3-POINT MAGNITUDE MATCHING (0, pi/3, 2*pi/3) ===")
def design_peaking_3pt(f0, Q, gain_db, mode="Q_pole", use_f32=True, fs=48000.0):
    G = (f32(10.0**(gain_db/20.0)) if use_f32 else 10.0**(gain_db/20.0))
    A = math.sqrt(G)
    if use_f32: A = f32(A)
    w0 = f32(2.0 * math.pi * f0 / fs) if use_f32 else (2.0 * math.pi * f0 / fs)
    if mode == "Q_pole":
        # H_a(s) = (s^2 + G*w0/Q*s + w0^2) / (s^2 + w0/Q*s + w0^2) -> pole Q_p = Q
        sig = f32(w0 / (2.0 * Q)) if use_f32 else (w0 / (2.0 * Q))
        gn_mul = G; gd_mul = 1.0
    elif mode == "sym_A":
        # alg_ver = 1: Q_p = Q * A
        sig = f32(w0 / (2.0 * Q * A)) if use_f32 else (w0 / (2.0 * Q * A))
        gn_mul = A; gd_mul = 1.0 / A
    elif mode == "alg0":
        # alg_ver = 0: Q_p = Q * G
        sig = f32(w0 / (2.0 * Q * G)) if use_f32 else (w0 / (2.0 * Q * G))
        gn_mul = 1.0; gd_mul = 1.0 / G

    disc_p = w0*w0 - sig*sig
    if use_f32:
        a1 = f32(-2.0 * f32(math.exp(-sig)) * f32(math.cos(f32(math.sqrt(disc_p)))))
        a2 = f32(math.exp(f32(-2.0 * sig)))
    else:
        a1 = -2.0 * math.exp(-sig) * math.cos(math.sqrt(disc_p))
        a2 = math.exp(-2.0 * sig)

    s32 = math.sqrt(3.0) / 2.0
    r1 = 1.0 + 0.5*a1 - 0.5*a2; i1 = s32*(a1 + a2)
    r2 = 1.0 - 0.5*a1 - 0.5*a2; i2 = s32*(a1 - a2)
    A1 = r1*r1 + i1*i1
    A2 = r2*r2 + i2*i2

    w1 = math.pi / 3.0; w2 = 2.0 * math.pi / 3.0
    d1 = w0*w0 - w1*w1; d2 = w0*w0 - w2*w2
    n1 = w0*w1*gn_mul/Q; k1 = w0*w1*gd_mul/Q
    n2 = w0*w2*gn_mul/Q; k2 = w0*w2*gd_mul/Q
    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1)
    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2)

    s0 = 1.0 + a1 + a2
    M0 = s0*s0
    M1 = A1 * h1_sq
    M2 = A2 * h2_sq
    B1 = M0 - 2.0*M1 + 2.0*M2
    B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2
    sB1 = math.sqrt(B1)
    W = 0.5*(s0 + sB1)
    b1 = 0.5*(s0 - sB1)
    b0 = 0.5*(W + math.sqrt(W*W + B2))
    b2 = W - b0
    return (b0, b1, b2, a1, a2)

a_rec = [1.0, -0.4398470926, 0.2699687118]
b_rec = [2.5807255342, -1.5723907720, -0.1782131431]
print(f"  Recovered:  b=[{b_rec[0]:+.10f}, {b_rec[1]:+.10f}, {b_rec[2]:+.10f}]  a=[1, {a_rec[1]:+.10f}, {a_rec[2]:+.10f}]")
for mode in ["Q_pole", "sym_A", "alg0"]:
    for use_f32 in [False, True]:
        b0, b1, b2, a1, a2 = design_peaking_3pt(10000.0, 1.0, 12.0, mode=mode, use_f32=use_f32)
        print(f"  {mode:6s} f32={int(use_f32)}: b=[{b0:+.10f}, {b1:+.10f}, {b2:+.10f}]  a=[1, {a1:+.10f}, {a2:+.10f}]")
