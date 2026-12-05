import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512

# Fast exact check: run oracle TP=1 on wave_dict and return exact output float at plateau (min over 254..270)
def oracle_tp1_out(wave_dict):
    L = [0.0] * N
    for idx, val in wave_dict.items():
        L[2*512 + idx] = val
    for k in range(230, 250):
        L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Use fixed plateau sample off=256 (guaranteed inside flat hold plateau 229..278)
    return out[2*(2*512 + 256)]

# Local 0-ULP TP=0 mapper: given float32 pk, return exact output at off=256
# Note: out decreases monotonically with pk!
_local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)
def tp0_out_for_pk(pk_f):
    _local_tp0.reset()
    L = [0.0] * N
    L[2*512 + 205] = pk_f
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = _local_tp0.process_interleaved(sig, 2, 512)
    return out[2*(2*512 + 256)]

def invert_pk_range(target_out, pk_est):
    uc = f2u(pk_est)
    # Expand until bracketed
    lo = uc - 40
    hi = uc + 40
    matches = []
    for u in range(lo, hi + 1):
        if tp0_out_for_pk(u2f(u)) == target_out:
            matches.append(u)
    return matches

# First, verify exact p18[5] and p18[6], p38[5], p38[6] via boundary bisection!
# Notice: for ANY single sample x[200] = A (exact), if we know the exact float32 pk_out(A) = A * h[5],
# wait: for p18, x={200: 1.0} has ONLY ONE nonzero sample -> pk = h_p18[5] = 0x3f86b1e8!
# Now for p18 with x={200: 1.0, idx: D}, pk = fl(h_p18[5] + fl(D * h_p18[m])) (assuming vDSP_conv float32)!
# Let's check for m = 0..11 of p18 (using base={200: 1.0} for m!=5, and checking p18 wins!)
# Wait: for base={200: 1.0}, if we put x[205-m] = D with sgn(D) = sgn(h_p18[m]):
#   - p18 peak at 205 = 1.0523 + |D * h_p18[m]|
#   - p78 peak at 206 = 1.0523 + D * h_p78[6 - (5 - m)] = 1.0523 + D * h_p18[10 - m]
#   Uh oh! If |h_p18[10-m]| > |h_p18[m]| and same sign, p78 could win!
#   Solution: for p18, use base={200: 1.0, 199: 0.25} (gives p18 = 1.089467, p78 = 1.024623, p38 = 0.969918 -> p18 leads by > 0.0648!).
#   Wait: check base_p18 exact float32 first!

def bisect_tap(phase_name, base_dict, base_pk_exact, n_peak, m, approx_h, D_init):
    idx = n_peak - m
    sgn = 1.0 if approx_h >= 0 else -1.0
    D0 = f32(sgn * D_init)
    wd = dict(base_dict)
    wd[idx] = f32(wd.get(idx, 0.0) + D0)
    out0 = oracle_tp1_out(wd)
    T_eff = u2f(0x3f353bd4)
    pk_est = T_eff / (out0 / 0.5)
    ms0 = invert_pk_range(out0, pk_est)
    if not ms0:
        print(f"  {phase_name} m={m:2d}: initial invert failed (pk_est={pk_est:.8f})")
        return approx_h
    # Notice: as |D| increases slightly, out DECREASES (pk INCREASES).
    # Find the exact float32 value of D where oracle_tp1_out(D) DROPS below out0!
    # Step D outward in coarse steps of ~ulp(base)/|approx_h| until out < out0
    step_D = max(abs(D0) * 1e-6, 1.5e-7 / max(abs(approx_h), 1e-4))
    u_lo = f2u(D0)  # gives out == out0 (remember for negative floats, larger magnitude = larger uint32!)
    # Check out at D0 + sgn * 3 * step_D
    D_hi = f32(D0 + sgn * 3.0 * step_D)
    wd[idx] = f32(base_dict.get(idx, 0.0) + D_hi)
    out_hi = oracle_tp1_out(wd)
    tries = 0
    while out_hi == out0 and tries < 10:
        D_hi = f32(D_hi + sgn * 3.0 * step_D)
        wd[idx] = f32(base_dict.get(idx, 0.0) + D_hi)
        out_hi = oracle_tp1_out(wd)
        tries += 1
    if out_hi >= out0:
        print(f"  {phase_name} m={m:2d}: failed to bracket drop! out0={hex(f2u(out0))} out_hi={hex(f2u(out_hi))}")
        return approx_h

    u_hi = f2u(D_hi)
    # Binary search between u_lo (out == out0) and u_hi (out < out0)
    while u_hi - u_lo > 1:
        u_mid = (u_lo + u_hi) // 2
        D_mid = u2f(u_mid)
        wd[idx] = f32(base_dict.get(idx, 0.0) + D_mid)
        om = oracle_tp1_out(wd)
        if om == out0:
            u_lo = u_mid
        else:
            u_hi = u_mid
            out_hi = om

    # At u_lo -> out == out0 (pk <= u2f(ms0[-1]))
    # At u_hi -> out == out_hi < out0 (pk >= u2f(ms_hi[0]))
    ms_hi = invert_pk_range(out_hi, T_eff / (out_hi / 0.5))
    # The EXACT jump boundary in pk is midpoint(ms0[-1], ms_hi[0])!
    # Wait: ms0[-1] + 1 == ms_hi[0]!
    pk_before = u2f(ms0[-1])
    pk_after  = u2f(ms_hi[0])
    pk_mid = 0.5 * (pk_before + pk_after)
    D_star = 0.5 * (u2f(u_lo) + u2f(u_hi))
    h_exact = (pk_mid - base_pk_exact) / D_star
    du = f2u(h_exact) - f2u(approx_h) if (h_exact * approx_h > 0) else 0
    print(f"  {phase_name} m={m:2d}: jump {hex(ms0[-1])}->{hex(ms_hi[0])} at D*={D_star:+.9f} | h={h_exact:+.10f} ({hex(f2u(h_exact))}) | cur={hex(f2u(approx_h))} (du={du:+d})")
    return h_exact

p18_cur = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_cur = [-0.020480744, 0.035808526, -0.063027567, 0.109933159,
           -0.216828023, 0.844061378, 0.503425050, -0.180230121,
            0.096458769, -0.056024095, 0.031711332, -0.031579370]

# First get exact base_p18 = {200: 1.0, 199: 0.25} and check exact p18[6] directly from {200: 1.0} + D at 199!
print("=== Step 1: p18[5] and p18[6] from {200: 1.0} ===")
h_p18_5 = u2f(0x3f86b1e8)  # already proven exact!
h_p18_6 = bisect_tap("p18", {200: 1.0}, h_p18_5, 205, 6, p18_cur[6], 0.25)

# Now base_p18 = {200: 1.0, 199: 0.25} has EXACT pk = f32(h_p18_5 + f32(0.25 * f32(h_p18_6)))!
base_p18_exact = f32(h_p18_5 + f32(0.25 * f32(h_p18_6)))
print(f"  base_p18 exact = {base_p18_exact:.10f} ({hex(f2u(base_p18_exact))})")
# Verify base_p18 on oracle!
o_b18 = oracle_tp1_out({200: 1.0, 199: 0.25})
print(f"  oracle verify base_p18: {invert_pk_range(o_b18, base_p18_exact)} (expected {hex(f2u(base_p18_exact))})")

print("\n=== Step 2: All 12 taps of p18 (base={200: 1.0, 199: 0.25}, D=0.25) ===")
p18_new = list(p18_cur)
p18_new[5] = h_p18_5
p18_new[6] = f32(h_p18_6)
for m in range(12):
    if m in (5, 6): continue
    # Keep D small enough that p18 stays strictly dominant: 0.25 works for all m except maybe m=4 (-0.11*0.25=+0.027 -> still p18 wins!)
    p18_new[m] = f32(bisect_tap("p18", {200: 1.0, 199: 0.25}, base_p18_exact, 205, m, p18_cur[m], 0.25))

print("\n=== Step 3: Exact p38[5] and p38[6] from symmetric {200: 1.0, 199: 1.0} + asymmetry ===")
# First check {200: 1.0, 199: 0.75} (base_p38)
o_b38 = oracle_tp1_out({200: 1.0, 199: 0.75})
ms_b38 = invert_pk_range(o_b38, 1.221632)
base_p38_exact = u2f(ms_b38[0])
print(f"  base_p38 ({'{200:1.0, 199:0.75}'}) = {base_p38_exact:.10f} ({[hex(u) for u in ms_b38]})")
# For p38[5] and p38[6]: vary x[200] around 1.0 (keeping x[199]=0.75) and x[199] around 0.75 (keeping x[200]=1.0)!
# Notice: in bisect_tap, wd[idx] = base + D, so base_pk_exact for base={200:1.0, 199:0.75} gives:
#   delta_pk = D * h[5] (for m=5) and D * h[6] (for m=6)!
p38_new = list(p38_cur)
for m in range(12):
    D0 = 0.125 if m in (5, 6) else 0.375
    p38_new[m] = f32(bisect_tap("p38", {200: 1.0, 199: 0.75}, base_p38_exact, 205, m, p38_cur[m], D0))

print("\n=== Summary C tables ===")
print("static const float TP_P18_K[12] = {")
for m in range(12):
    print(f"    {p18_new[m]:+.10f}f, /* {hex(f2u(p18_new[m]))} */")
print("};")
print("static const float TP_P38_K[12] = {")
for m in range(12):
    print(f"    {p38_new[m]:+.10f}f, /* {hex(f2u(p38_new[m]))} */")
print("};")
print(f"Sum(p18) = {sum(p18_new):.10f}, Sum(p38) = {sum(p38_new):.10f}")
