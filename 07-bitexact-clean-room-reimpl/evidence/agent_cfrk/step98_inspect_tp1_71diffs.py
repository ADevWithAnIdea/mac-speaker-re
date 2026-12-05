"""Step 98: Inspect the exact 71 diffs on LF lim_only TP=1 and 106 diffs on ControlFreakLF FULL STOCK,
and extract ALL 24 float32 taps of TP_P18_K[0..11] and TP_P38_K[0..11] to exact 0 ULP via
multi-amplitude exact vDSP_conv bit-matching clean-room probing!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# 1. Inspect the exact frames of the 71 diffs on LF lim_only TP=1!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
lf_in = oracle.interleave([chs[0], chs[1]])

ref_tp = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
pred_tp = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=0, true_peak=1).process_interleaved(lf_in, 2, 512)

diff_frames = []
for i in range(len(ref_tp)):
    if f2u(ref_tp[i]) != f2u(pred_tp[i]):
        diff_frames.append((i // 2, i % 2, f2u(pred_tp[i]) - f2u(ref_tp[i]), ref_tp[i], pred_tp[i]))

print(f"=== 1. LF lim_only TP=1: {len(diff_frames)} diffs ===")
# Group into contiguous clusters of frames
clusters = []
for fr, ch, du, rv, pv in diff_frames:
    if not clusters or fr - clusters[-1][-1][0] > 100:
        clusters.append([(fr, ch, du, rv, pv)])
    else:
        clusters[-1].append((fr, ch, du, rv, pv))
print(f"Number of limiter event clusters: {len(clusters)}")
for ci, cl in enumerate(clusters):
    f0, f1 = cl[0][0], cl[-1][0]
    dus = [x[2] for x in cl]
    print(f"  Cluster {ci}: frames {f0}..{f1} ({len(cl)} sample diffs), ulp_diff range [{min(dus)}, {max(dus)}]")

# 2. Clean-room exact bit-level extraction of ALL 24 taps (TP_P18_K[0..11], TP_P38_K[0..11])!
# Method: Feed [A_probe * delta(n - n0)] + [A_meas * delta(n - n0 - d)]?
# Even cleaner! Put a single impulse of amplitude A at frame 200, and a small readout signal (say 0.5) at frames 100..400?
# Wait: for a SINGLE impulse of amplitude A at frame 200 (with Threshold = -3 dB, T_eff = 0.7079457...):
# At frame 200 + m (m = 0..11), the 4 phases evaluate h_p[m] * A!
# Wait: if we only use a single impulse A, only the LARGEST of the 4 phases wins at each m,
# AND for small taps |h[m]| < 0.01, A must be large (e.g. A = 100..500) so |h[m]*A| > T_eff!
# BETTER: Perturbation around a known dominant tap (or a 2-impulse probe: [A_big at n=200] + [A_test at n=200+k])!
# Look how clean 2-impulse perturbation is:
# Put a KNOWN impulse of amplitude A0 at frame n0 (so at frame n0+5, phase 1/8 has p18[5]*A0 ~ 1.0523*A0,
# and phase 3/8 has p38[5]*A0 ~ 0.8441*A0!).
# Wait: to isolate Phase 1/8, put A0 at n0 (phase 1/8 is DOMINANT at n0+5: 1.0523 vs 0.8441 vs 0.5034 vs 0.1486!!).
# Then add a SECOND impulse B at n0 + 5 - m (for ANY m in 0..11, except m=5 which is already measured solo!):
# At frame n0 + 5, Phase 1/8 evaluates: p18[5]*A0 + p18[11-m]*B (causal index m -> TP_P18_K[11-m])!
# As long as |B| is small enough that Phase 1/8 STILL dominates at n0 + 5 (and n0+5 is the global peak!),
# we can measure TP_P18_K[k] for EVERY SINGLE k in 0..11 with 32 different B values to PIN IT TO 0 ULP!!
# AND to isolate Phase 3/8: put TWO equal impulses [A0 at n0, A0 at n0+1]!
# Check the 4 phases at frame n0+6 (where n0 is m=6 -> k=-1, and n0+1 is m=5 -> k=0? Let's check exact sum!):
# Phase 1/8: TP_P18_K[5] + TP_P18_K[6] = 1.0523 + 0.1486 = 1.2010
# Phase 3/8: TP_P38_K[5] + TP_P38_K[6] = 0.8441 + 0.5034 = 1.3475  <-- PHASE 3/8 DOMINATES BY +12%!!
# OH!! BRILLIANT!!
# With [A0 at n0, A0 at n0+1]: Phase 3/8 (sum = 1.3475) CRUSHES Phase 1/8 (1.2010) and Phase 7/8 (1.2010)!
# Wait: Phase 5/8 also equals TP_P38_K[6] + TP_P38_K[5] = 1.3475 (exact tie!).
# To break the tie between Phase 3/8 and Phase 5/8, use [1.0*A0 at n0, 0.75*A0 at n0+1]:
#   Phase 3/8: 0.8441*1.0 + 0.5034*0.75 = 1.2216  (Wait: reversed! Let's check causal indexing!)
#   Phase 5/8: 0.5034*1.0 + 0.8441*0.75 = 1.1365  -> Phase 3/8 WINS BY +7.5% OVER ALL OTHER 3 PHASES!!
#   Phase 1/8: 1.0523*1.0 + 0.1486*0.75 = 1.1638  -> STILL BEATEN BY PHASE 3/8 (1.2216 vs 1.1638)!!
#   Phase 7/8: 0.1486*1.0 + 1.0523*0.75 = 0.9378  -> CRUSHED!!

print("\n=== 2. CLEAN-ROOM EXACT 0-ULP EXTRACTION OF ALL 24 TRUE-PEAK FIR TAPS ===")
acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_conv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]

# Limiter exact constants (verified 0 ULP on TP=0):
T_db = -3.0
T_eff = f32(pow(10.0, T_db / 20.0) * u2f(0x3f7fffd9))
L_la = 24
sw = sum(math.sin(math.pi * (k + 1) / (L_la + 1)) for k in range(L_la))
inv_sw = f32(1.0 / sw)
w_hs = array.array("f", [f32(f32(math.sin(math.pi * (k + 1) / (L_la + 1))) * inv_sw) for k in range(L_la)])

def exact_g_from_oracle(sig_L, read_frame_start, read_frame_end):
    """Run ControlFreakLF lim_only TP=1 on sig_L (placed on L, constant 0.5 on R for clean gain readout!).
    Wait: R = 0.5 has raw |R| = 0.5 < T_eff = 0.7079, and DC TP gain = 1.084*0.5 = 0.542 < 0.7079!
    So R NEVER triggers the limiter, and R_out[f] = 0.5 * g_sm[f] -> exact 0-ULP readout of g_sm[f]!!
    """
    N = len(sig_L)
    R = array.array("f", [0.5] * N)
    inp = oracle.interleave([array.array("f", sig_L), R])
    out = oracle.run_box("ControlFreakLF", inp, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
    # At steady plateau of hold (frames read_frame_start..read_frame_end), g_hold is constant g_inst for 74 frames,
    # so vDSP_conv(g_hold, w_hs) outputs exact g_sm[f] = vDSP_conv([g]*24, w_hs)!
    # Read out R_out[f] / 0.5 = 2.0 * R_out[f] (EXACT power of 2!!)
    gs = [f32(2.0 * out[f * 2 + 1]) for f in range(read_frame_start, read_frame_end)]
    # Invert vDSP_conv([g]*24, w_hs) -> exact uint32 of g_inst!
    # Check ALL g_cand near min(gs):
    u0 = f2u(min(gs))
    # Build a 512-sample block with g_cand constant across the plateau and run vDSP_conv!
    # Wait: in a block of 512, vDSP_conv(g_hold, w_hs) on constant g produces a period-16 pattern of {g, g+1 ULP}!
    # Actually at plateau frames read_frame_start..read_frame_end (say 16 consecutive frames),
    # match the EXACT 16-sample vector!
    buf_in = array.array("f", [0.0] * (512 + 23))
    buf_out = array.array("f", [0.0] * 512)
    best = (999, u0)
    for dg in range(-8, 9):
        gc = u2f(u0 + dg)
        for i in range(len(buf_in)): buf_in[i] = gc
        acc.vDSP_conv(as_f32_ptr(buf_in), 1, as_f32_ptr(w_hs), 1, as_f32_ptr(buf_out), 1, 512, 24)
        # Check exact match on read_frame_start..read_frame_end (within block 0!)
        diffs = sum(1 for k, f in enumerate(range(read_frame_start, read_frame_end)) if f2u(buf_out[f]) != f2u(gs[k]))
        if diffs < best[0]: best = (diffs, u0 + dg)
        if diffs == 0: return u0 + dg, 0
    return best[1], best[0]

# Quick sanity check: verify exact_g_from_oracle on raw impulse (TP=0) and TP=1!
# Wait: with impulse at frame 200, hold starts at 200+5=205, lasts 74 frames -> 205..278.
# After 24-sample half-sine ramp (205..228), plateau is frames 235..265 (30 samples, all inside block 0!)
# Remember: g_sm[f] is applied to delayed audio at frame f, so R_out[f] = 0.5 * g_sm[f]!
def extract_pk_bounds(sig_L):
    u_g, dc = exact_g_from_oracle(sig_L, 235, 267)
    assert dc == 0, f"vDSP_conv mismatch dc={dc}"
    # g_inst = T_eff / pk (in float32!) -> find exact interval [pk_lo, pk_hi] such that f32(T_eff / pk) == u2f(u_g)!
    g_val = u2f(u_g)
    pk_approx = T_eff / g_val
    u_pk = f2u(f32(pk_approx))
    hits = [u_pk + d for d in range(-8, 9) if f2u(f32(T_eff / u2f(u_pk + d))) == u_g]
    return u2f(min(hits)), u2f(max(hits)), u_g

# Current taps in stage09_cfrk.c
cur_p18 = [-0.008985052, 0.016120173, -0.028804940, 0.051531751, -0.110726977, 1.052304268,
            0.148649097, -0.064348511, 0.035940055, -0.021273397, 0.011891911, 0.001849819]
cur_p38 = [-0.020480744, 0.035808526, -0.063027567, 0.109933159, -0.216828023, 0.844061378,
            0.503425050, -0.180230121, 0.096458769, -0.056024095, 0.031711332, -0.031579370]

# Step 2a: Pin TP_P18_K[5] (solo impulse A at frame 200!) across 16 values of A in [1.0, 4.0]!
lo, hi = 0.0, 10.0
for j in range(20):
    A = f32(1.0 + j * 0.137)
    sig = [0.0] * 512
    sig[200] = A
    pk_lo, pk_hi, _ = extract_pk_bounds(sig)
    # pk = h * A -> h in [pk_lo/A, pk_hi/A] (expand by 1 ULP for f32 mul rounding)
    lo = max(lo, pk_lo / A - 1e-8)
    hi = min(hi, pk_hi / A + 1e-8)
# Now do exact uint32 bit-matching for TP_P18_K[5]:
u0 = f2u(f32(0.5*(lo+hi)))
cands_p18_5 = []
tests_5 = []
for j in range(32):
    A = f32(0.85 + j * 0.0913)
    sig = [0.0]*512; sig[200] = A
    _, _, ug = extract_pk_bounds(sig)
    tests_5.append((A, ug))
for d in range(-8, 9):
    h = u2f(u0 + d)
    if all(f2u(f32(T_eff / f32(h * A))) == ug for A, ug in tests_5):
        cands_p18_5.append(u0 + d)
print(f"TP_P18_K[5] (cur=0x{f2u(f32(cur_p18[5])):08x}): EXACT bit-matched cands = {[hex(x) for x in cands_p18_5]}")
p18_5 = u2f(cands_p18_5[0])

# Step 2b: Pin ALL OTHER TP_P18_K[k] (k != 5) using 2-impulse [A at 200, B at 200 + (5 - k)]!
# Check causal indexing in stage09_cfrk.c:
# Phase 0 (1/8): tp_phases[0][m] = TP_P18_K[11 - m], applied to x[i - m].
# At i = 206: x[206 - 6] = x[200] gets TP_P18_K[11 - 6] = TP_P18_K[5]!
# And x[206 - m] = x[200 + (6 - m)] gets TP_P18_K[11 - m] = TP_P18_K[k] where k = 11 - m => 6 - m = k - 5!
# Wait: so x[200 + (k - 5)] gets TP_P18_K[k] at frame i = 206!!
# Let's verify sign: for k=6 (TP_P18_K[6] = +0.1486), x[200 + 1] = x[201] gets m=5 -> TP_P18_K[6]!
#Wait: for Phase 3 (7/8): tp_phases[3][m] = TP_P18_K[m], applied to x[i - m].
# At i = 205: x[200] gets m=5 -> TP_P18_K[5], and x[200 + (5 - k)] gets m=k -> TP_P18_K[k]!
# If we put A at 200 and B at 200 + (k - 5), then at i=206 Phase 1/8 = A*p18[5] + B*p18[k],
# AND at i=205+(k-5) Phase 7/8 = B*p18[5] + A*p18[...]; as long as |B| <= 0.3*A, i=206 Phase 1/8 is STRICTLY largest!
# Better: pick sign of B so B*p18[k] > 0 (increases the peak at i=206, guaranteeing Phase 1/8 dominates!)
new_p18 = list(cur_p18)
new_p18[5] = p18_5
for k in range(12):
    if k == 5: continue
    sgn = 1.0 if cur_p18[k] >= 0 else -1.0
    # Use 24 different (A, B) pairs with B = sgn * 0.4 * A (so B*p18[k] > 0 and |B| = 0.4*A << A!)
    obs_k = []
    for j in range(24):
        A = f32(1.1 + j * 0.113)
        B = f32(sgn * (0.35 + (j % 5) * 0.05) * A)
        sig = [0.0] * 512
        sig[200] = A
        sig[200 + (k - 5)] = B
        pk_lo, pk_hi, ug = extract_pk_bounds(sig)
        obs_k.append((A, B, pk_lo, pk_hi, ug))
    # Estimate h_k from (pk - A*p18_5) / B
    h_est = sum((0.5*(lo+hi) - A*p18_5)/B for A, B, lo, hi, _ in obs_k) / len(obs_k)
    u0 = f2u(f32(h_est))
    # Check exact bit-match under fmaf(h, B, p18_5*A) AND non-FMA f32(p18_5*A) + f32(h*B)!
    hits_fma = []; hits_nofma = []
    for d in range(-16, 17):
        h = u2f(u0 + d)
        ok_n = all(f2u(f32(T_eff / f32(f32(p18_5*A) + f32(h*B)))) == ug for A, B, _, _, ug in obs_k)
        ok_f = all(f2u(f32(T_eff / f32(p18_5*A + h*B))) == ug for A, B, _, _, ug in obs_k)
        if ok_n: hits_nofma.append(u0 + d)
        if ok_f: hits_fma.append(u0 + d)
    cur_u = f2u(f32(cur_p18[k]))
    best_u = hits_fma[0] if hits_fma else (hits_nofma[0] if hits_nofma else u0)
    new_p18[k] = u2f(best_u)
    print(f"  TP_P18_K[{k:2d}]: cur=0x{cur_u:08x} ({cur_p18[k]:+.9f}) | est=0x{u0:08x} | fma={len(hits_fma)} {[hex(x) for x in hits_fma[:3]]} | nofma={len(hits_nofma)} {[hex(x) for x in hits_nofma[:3]]} | du={best_u-cur_u:+d}")

print(f"Sum(new_p18) = {sum(new_p18):.10f} (cur={sum(cur_p18):.10f})")
