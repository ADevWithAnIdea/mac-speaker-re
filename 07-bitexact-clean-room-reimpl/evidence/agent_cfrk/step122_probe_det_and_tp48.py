import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"

print("================ PART 1: Inspect the ONLY 2 peak events in LF lim_only TP=1 (blk 188) ================")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([chs_in[0], chs_in[1]])

# Extract TP taps from stage09_cfrk.c
p18_k = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
         -0.110726977, 1.052304268, 0.148649097, -0.064348511,
          0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_k = [-0.020480744, 0.035808526, -0.063027567, 0.109933159,
         -0.216828023, 0.844061378, 0.503425050, -0.180230121,
          0.096458769, -0.056024095, 0.031711332, -0.031579370]
# Build causal order m=0..11 as in stage09_cfrk.c:
# Wait: check how stage09_cfrk.c builds tp_phases[0..3]!
p58_k = list(reversed(p38_k))
p78_k = list(reversed(p18_k))
# Note: in causal convolution y[n] = sum_{m=0..11} h[m]*x[n-m], k = m - 5 (or m = 5+k -> wait let's check!)
# Let's probe ALL 48 taps directly on the oracle!

print("\n================ PART 2: Probe ALL 4 phases (p18, p38, p58, p78) of TP_48 on oracle ================")
# Helper: run TP=1 on a 4-block signal where block 2 has the test waveform around off=200..220,
# and off=225..245 has 0.5 so we read the exact g_inst plateau at off=256!
# Then match that exact output against TP=0 at off=205 to get exact float32 pk_oracle!
N = 4 * 512
def get_tp1_pk(wave_dict):
    L = [0.0] * N
    for idx, val in wave_dict.items():
        L[2*512 + idx] = val
    for k in range(230, 250):
        L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Find which sample had minimum gain (in case peak shifted by 1 sample!)
    # Check plateau at off=256..270: minimum output / 0.5
    vals = [out[2*(2*512 + o)] for o in range(254, 270)]
    target = min(vals)
    # Approximate pk from T_eff / (target / 0.5)
    T_eff = u2f(0x3f353bd4)
    pk_est = T_eff / (target / 0.5)
    # Match exact float32 pk_est via TP=0!
    L0 = [0.0] * N
    for k in range(230, 250): L0[2*512 + k] = 0.5
    uc = f2u(pk_est)
    # Find exact range of u matching target
    # Quick binary search for first u where min_o0 <= target
    lo, hi = uc - 20, uc + 20
    matches = []
    for u in range(lo, hi + 1):
        L0[2*512 + 205] = u2f(u)
        s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
        o0 = oracle.run_box(box_lf, s0, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 0)])
        m0 = min(o0[2*(2*512 + o)] for o in range(254, 270))
        if m0 == target:
            matches.append(u)
    return matches

# Step A: Measure p18 (wins on solo impulse 1.0 at off=200!)
# For causal y[n] = sum_{m=0..11} h[m] x[n-m]:
# Peak occurs at n = 200 + 5 = 205 (for p18, max tap is m=5 = 1.052304268) OR n = 200 + 6 = 206 (for p78, max tap is m=6 = 1.052304268)!
# Wait: if we put x[200] = 1.0 AND x[200 + d] = eps (with eps = 0.25, exact power of 2!):
#   - At n = 205 (p18): y_p18[205] = h_p18[5]*1.0 + h_p18[5 - d]*eps
#   - At n = 206 (p78): y_p78[206] = h_p78[6]*1.0 + h_p78[6 - d]*eps
# WAIT A SECOND! If p78 = rev(p18), then h_p78[6 - d] = h_p18[11 - (6 - d)] = h_p18[5 + d]!!
# So with x[200] = 1.0 and x[200 + d] = eps:
#   p18 sees h_p18[5 - d] while p78 sees h_p18[5 + d]!
#   Whichever has LARGER sign*eps wins!
#   So by setting eps = +0.25 when h_p18[5-d] > 0 (and -0.25 when < 0), we force the POSITIVE-contribution phase to win!
#   Even better: put a 2-sample base [1.0, 0.2] at [200, 201]:
#     - p18 at n=205: h_p18[5]*1.0 + h_p18[4]*0.2 = 1.0523 - 0.1107*0.2 = 1.030
#     - p78 at n=206: h_p78[6]*1.0 + h_p78[5]*0.2 = 1.0523 + 0.1486*0.2 = 1.082! (p78 WINS cleanly over ALL other phases!)
#     - p18 at [200, 199] = [1.0, 0.2]: h_p18[5]*1.0 + h_p18[6]*0.2 = 1.082! (p18 WINS cleanly over ALL other phases!)
#     - p38 at [200, 199] = [1.0, 1.0]: h_p38[5]+h_p38[6] = 0.844 + 0.503 = 1.347! (Wait: p18 gives 1.052+0.149=1.201, p58 gives 0.503+0.844=1.347 — tie! Add small asymmetry [200: 1.0, 199: 0.75] -> p38: 0.844*1 + 0.503*0.75 = 1.221, p58: 0.503*1 + 0.844*0.75 = 1.136 -> p38 WINS cleanly!)
#     - p58 at [200: 0.75, 199: 1.0] -> p58 WINS cleanly!

# Let's test this cleanly for ALL 4 phases and ALL 12 taps!
print("Testing 4-phase selective base signals:")
bases = {
    "p18": {200: 1.0, 199: 0.5},       # peak at n=205, tap 5=200, tap 6=199 -> y ~ 1.0523 + 0.0743 = 1.1266
    "p78": {200: 1.0, 201: 0.5},       # peak at n=206, tap 6=200, tap 5=201 -> y ~ 1.0523 + 0.0743 = 1.1266
    "p38": {200: 1.0, 199: 0.75},      # peak at n=205, tap 5=200, tap 6=199 -> y ~ 0.8441 + 0.3776 = 1.2216 (vs p58: 0.5034+0.6330=1.1365)
    "p58": {200: 0.75, 199: 1.0},      # peak at n=205, tap 5=200, tap 6=199 -> y ~ 0.5034*0.75+0.8441*1 = 1.2216
}
for name, bd in bases.items():
    ms = get_tp1_pk(bd)
    print(f"  base {name}: matches={[hex(u) for u in ms]} ({[u2f(u) for u in ms]})")

# Now extract EVERY tap m=0..11 of p18 and p38 by adding delta = ±0.25 at sample (n_peak - m) (checking sign so it INCREASES peak!)
def extract_phase_taps(name, base_dict, n_peak, approx_h):
    print(f"\n--- Extracting exact taps for {name} (n_peak={n_peak}) ---")
    base_ms = get_tp1_pk(base_dict)
    base_val = 0.5 * (u2f(base_ms[0]) + u2f(base_ms[-1]))
    extracted = []
    for m in range(12):
        idx = n_peak - m
        # Pick perturbation sign = sign(approx_h[m]) so peak strictly increases
        sgn = 1.0 if approx_h[m] >= 0 else -1.0
        # Use delta = 0.25 (or 0.125 if idx in base_dict)
        delta = sgn * 0.25
        wd = dict(base_dict)
        wd[idx] = wd.get(idx, 0.0) + delta
        ms = get_tp1_pk(wd)
        if not ms:
            print(f"  m={m:2d} (idx={idx}): NO MATCH!")
            extracted.append(approx_h[m])
            continue
        v_lo, v_hi = u2f(ms[0]), u2f(ms[-1])
        h_lo = (v_lo - base_val) / delta if delta > 0 else (v_hi - base_val) / delta
        h_hi = (v_hi - base_val) / delta if delta > 0 else (v_lo - base_val) / delta
        h_mid = 0.5 * (h_lo + h_hi)
        # Also test with larger delta=1.0 (for small taps m!=5,6) to get 4x sharper precision!
        if idx not in base_dict and abs(approx_h[m]) < 0.3:
            delta2 = sgn * 2.0
            wd2 = dict(base_dict)
            wd2[idx] = delta2
            ms2 = get_tp1_pk(wd2)
            if ms2:
                v2_lo, v2_hi = u2f(ms2[0]), u2f(ms2[-1])
                h_lo = (v2_lo - base_val) / delta2 if delta2 > 0 else (v2_hi - base_val) / delta2
                h_hi = (v2_hi - base_val) / delta2 if delta2 > 0 else (v2_lo - base_val) / delta2
                h_mid = 0.5 * (h_lo + h_hi)
        diff = h_mid - approx_h[m]
        print(f"  m={m:2d}: approx={approx_h[m]:+.10f} ({hex(f2u(approx_h[m]))}) | extr={h_mid:+.10f} ({hex(f2u(h_mid))}) | diff={diff:+.3e}")
        extracted.append(h_mid)
    return extracted

# Note: check causal order m=0..11!
# Wait: for p18: tap m=5 is 1.052304268, tap m=6 is 0.148649097 -> p18_k[0..11] IS causal order m=0..11!
# Wait: check sign! If base p18 = {200: 1.0, 199: 0.5} gave 1.1266, then at n=205: m=5 -> 200, m=6 -> 199!
# So causal h[m] = p18_k[m]!
e_p18 = extract_phase_taps("p18", {200: 1.0, 199: 0.5}, 205, p18_k)
e_p78 = extract_phase_taps("p78", {200: 1.0, 201: 0.5}, 206, p78_k)
e_p38 = extract_phase_taps("p38", {200: 1.0, 199: 0.75}, 205, p38_k)
e_p58 = extract_phase_taps("p58", {200: 0.75, 199: 1.0}, 205, p58_k)
