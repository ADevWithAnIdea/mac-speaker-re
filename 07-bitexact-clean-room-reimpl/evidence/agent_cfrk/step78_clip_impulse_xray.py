"""Step 78: THE HARD-CLIP IMPULSE X-RAY!
1) Feed A*delta[0] (A=3.0 vs A=0.5) into flavor=0, os=0, de=12 -> read EXACT h_post[0..20] of DeEsser to 24-bit precision!
2) Feed A*delta[64] (A=1.5 vs A=0.5, and A=1.8) into flavor=0, os=1, de=0 -> read EXACT OS1_HALF[0..24] to 24-bit precision!
3) Measure exact |H_det(f)| of the 7k/13k detector at integer-cycle frequencies f = k * 93.75 Hz to 1e-6 dB!
4) Inspect the 48-tap TruePeak FIR frequency response + solve multi-probe exact p18[0..11]!
"""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. HARD-CLIP IMPULSE X-RAY OF DE-ESSER (flavor=0, os=0, de=12)!
# =========================================================================
print("=== 1. HARD-CLIP IMPULSE X-RAY OF DE-ESSER (de=12, f0=10k, Q=1) ===")
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 10, 0), ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 17, 20.0)]

# Note: b0_p ≈ 0.3875. At A = 3.0, u[0] = 3.0 * 0.3875 = 1.1625 > 1.0 (clips ONLY sample 0!),
# while |u[1]| ≈ 3.0 * 0.066 = 0.20 < 1.0 (zero other clips!).
# At A = 3.5, u[0] = 3.5 * 0.3875 = 1.356 > 1.0, |u[1]| ≈ 0.23 < 1.0.
# Taking (y(3.5) - 3.5/3.0*y(3.0)) or y(3.0) - 6*y(0.5) gives EXACT -Delta * h_post[n] for ALL n >= 0!
def run_imp_de(A):
    s = array.array("f", [0.0]*(512*2))
    s[0] = f32(A); s[1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_de0)
    return [r[i*2] for i in range(32)]

y_lin = run_imp_de(0.5)
y_c1  = run_imp_de(3.0)
y_c2  = run_imp_de(3.5)

# Pure h_post response from difference of two clipped impulses!
# For A=3.0: y(3.0)[n] = 3.0*delta[n] - (3.0*b0_p - 1/S_safe) * h_post[n]
# For A=3.5: y(3.5)[n] = 3.5*delta[n] - (3.5*b0_p - 1/S_safe) * h_post[n]
# Subtract: y(3.5)[n] - y(3.0)[n] = 0.5*delta[n] - (0.5 * b0_p) * h_post[n]!
#Wait: for n >= 1, d[n] = y(3.0)[n] - y(3.5)[n] = (0.5 * b0_p) * h_post[n] = (0.5 / b0_b) * h_post[n]!!
# And at n = 0: h_post[0] = b0_b, so y(3.5)[0] - y(3.0)[0] = 0.5 - 0.5*(b0_p * b0_b) = 0.0! (Check!)
# Even better: for y_c1[0] = 3.0 - (3.0*b0_p - 1/S_safe)*b0_b = 3.0 - 3.0 + b0_b/S_safe = b0_b / S_safe!!
# WAIT A SECOND!! y_c1[0] IS LITERALLY `b0_b / S_safe` DIRECTLY TO 24-BIT PRECISION!!
S_safe = f32(1.0 + f32(1e-6))
b0_b_exact = y_c1[0] * float(S_safe)
print(f"  y(3.0)[0] = {y_c1[0]:.10f} ({hex(f2u(y_c1[0]))}), y(3.5)[0] = {y_c2[0]:.10f} ({hex(f2u(y_c2[0]))})")
print(f"  => EXACT b0_b = {b0_b_exact:.10f} ({hex(f2u(f32(b0_b_exact)))})")

# Now extract exact h_post[n] for n = 0..15!
# From y(3.0)[n] for n >= 1: y(3.0)[n] = -(3.0/b0_b - 1/S_safe) * h_post[n]!
# Even cleaner: from y(3.0)[n] - y(3.5)[n] = (0.5 / b0_b) * h_post[n] => h_post[n] = 2.0 * b0_b * (y(3.0)[n] - y(3.5)[n])!
h_post = [b0_b_exact] + [2.0 * b0_b_exact * (y_c1[n] - y_c2[n]) for n in range(1, 16)]
print("  Exact h_post[0..8]:")
for n in range(9):
    print(f"    h[{n}] = {h_post[n]:+.10f}")

# Solve EXACT (a1_b, a2_b) from h_post[n] + a1*h_post[n-1] + a2*h_post[n-2] = 0 for n >= 3!
# Using n = 3, 4 (and check n = 5, 6, 7!):
#   a1*h[2] + a2*h[1] = -h[3]
#   a1*h[3] + a2*h[2] = -h[4]
det = h_post[2]*h_post[2] - h_post[1]*h_post[3]
a1_b = (-h_post[3]*h_post[2] + h_post[4]*h_post[1]) / det
a2_b = (-h_post[4]*h_post[2] + h_post[3]*h_post[3]) / det
b0_b = h_post[0]
b1_b = h_post[1] + a1_b * h_post[0]
b2_b = h_post[2] + a1_b * h_post[1] + a2_b * h_post[0]
print(f"\n  EXACT DE-ESSER BOOST COEFFS (from clip X-ray!):")
print(f"    b0_b = {b0_b:+.10f} ({hex(f2u(f32(b0_b)))})")
print(f"    b1_b = {b1_b:+.10f} ({hex(f2u(f32(b1_b)))})")
print(f"    b2_b = {b2_b:+.10f} ({hex(f2u(f32(b2_b)))})")
print(f"    a1_b = {a1_b:+.10f} ({hex(f2u(f32(a1_b)))})")
print(f"    a2_b = {a2_b:+.10f} ({hex(f2u(f32(a2_b)))})")
# Check recurrence residual for n = 5, 6, 7, 8!
for n in range(5, 9):
    res = h_post[n] + a1_b*h_post[n-1] + a2_b*h_post[n-2]
    print(f"    recurrence check n={n}: res = {res:+.3e}")
# Check DC gain = (b0+b1+b2)/(1+a1+a2) and |H(w)| at 0, pi/3, w0, 2pi/3, pi!
print(f"    DC gain = {(b0_b+b1_b+b2_b)/(1+a1_b+a2_b):.10f}")
for nm, f in [("pi/3 (8k)", 8000.0), ("w0 (10k)", 10000.0), ("2pi/3 (16k)", 16000.0), ("pi (24k)", 24000.0)]:
    z = cmath.exp(-1j * 2 * math.pi * f / 48000.0)
    H = abs((b0_b + b1_b*z + b2_b*z*z) / (1.0 + a1_b*z + a2_b*z*z))
    print(f"    |H({nm:11s})| = {20*math.log10(H):+.8f} dB")

# =========================================================================
# 2. HARD-CLIP IMPULSE X-RAY OF 2x OVERSAMPLING FIR (flavor=0, os=1, de=0)!
# =========================================================================
print("\n=== 2. HARD-CLIP IMPULSE X-RAY OF 2x OS FIR (os_mode=1) ===")
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
          ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
def run_imp_os(A):
    s = array.array("f", [0.0]*(512*2))
    s[64*2] = f32(A); s[64*2+1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_os0)
    return [r[i*2] for i in range(64, 113)] # frames 64..112 (lag -24..+24 around 88!)

# u[0] ≈ 0.375, u[1] ≈ 0.29165.
# At A = 1.4: 2*A*u[0] = 1.050 > 1.0 (clips ONLY center tap k=0!), 2*A*u[1] = 0.8166 < 1.0 (NO other tap clips!).
# At A = 1.6: 2*A*u[0] = 1.200 > 1.0 (clips ONLY center tap k=0!), 2*A*u[1] = 0.9333 < 1.0 (NO other tap clips!).
# Difference: y(1.6) - (1.6/1.4)*y(1.4)? Even simpler:
#   y(1.4)[k] = 1.4 * y_lin[k] - (2*1.4*u[0] - 1/S_safe) * u[2*k]
#   y(1.6)[k] = 1.6 * y_lin[k] - (2*1.6*u[0] - 1/S_safe) * u[2*k]
# So: 1.6*y(1.4)[k] - 1.4*y(1.6)[k] = (1.6 - 1.4) * (1/S_safe) * u[2*k] = (0.2 / S_safe) * u[2*k]!!
# WAIT A SECOND!! THAT GIVES **EVERY SINGLE EVEN TAP u[0], u[2], u[4], ..., u[24]** DIRECTLY TO 24-BIT PRECISION!!
# AND FOR ODD TAPS u[1], u[3], ..., u[23]:
#   Put A = 1.5 at t=64 AND B = 1.5 at t=65 (NO! Even simpler: put A = 2.0 at t=64 -> clips k=0 AND k=±1,
#   subtract the k=0 clip -> gives u[2k-1] + u[2k+1]! OR put A = 2.0 at t=64 AND B = 2.0 at t=65 so midpoint k=+1
#   has 2*A*(u[1] + u[1]) = 4*2*0.29165 = 2.33 > 1.0 while k=0 has 2*A*(u[0]+u[2]) = 1.93 -> wait, we want ONLY k=+1 to clip!
#   At t=64 put A=1.0, at t=65 put A=1.0:
#     k=0 (at t=64): 2*(u[0] + u[2]) = 2*(0.375 + 0.1089) = 0.9677 < 1.0 (NO CLIP!)
#     k=+1 (midway): 2*(u[1] + u[1]) = 4*0.29165 = 1.1666 > 1.0 (CLIPS ONLY k=+1!!)
#     k=+2 (at t=65): 2*(u[0] + u[2]) = 0.9677 < 1.0 (NO CLIP!)
#   OHHHHHHH!! GENIUS!! (1.0 at t=64, 1.0 at t=65) CLIPS **ONLY** THE SINGLE ODD SAMPLE k=+1,
#   SO IT DIRECTLY READS OUT **EVERY SINGLE ODD TAP u[1], u[3], u[5], ..., u[23]** TO FULL 24-BIT FLOAT32 PRECISION!!
y_os_14 = run_imp_os(1.4)
y_os_16 = run_imp_os(1.6)
u_even = {}
for m in range(0, 13): # lag +m => tap 2*m
    # Check both +m and -m (index 24+m and 24-m)!
    v_p = (1.6 * y_os_14[24 + m] - 1.4 * y_os_16[24 + m]) * float(S_safe) / 0.2
    v_m = (1.6 * y_os_14[24 - m] - 1.4 * y_os_16[24 - m]) * float(S_safe) / 0.2
    u_even[2*m] = 0.5 * (v_p + v_m)

def run_pair_os(A):
    s = array.array("f", [0.0]*(512*2))
    s[64*2] = f32(A); s[64*2+1] = f32(A)
    s[65*2] = f32(A); s[65*2+1] = f32(A)
    r = oracle.run_box("ControlFreakHF", s, 2, block_size=512, overrides=ov_os0)
    return [r[i*2] for i in range(64, 113)]

# Check A=0.90 (4*0.90*0.29165 = 1.0499 > 1.0, k=0 is 0.871 < 1.0) and A=1.00 (1.1666 > 1.0, k=0 is 0.968 < 1.0)!
y_p09 = run_pair_os(0.90)
y_p10 = run_pair_os(1.00)
# 1.00*y_p09[n] - 0.90*y_p10[n] = (0.10 / S_safe) * u[|2*(n - 24) - 1|]!
# Check n = 24 (frame 88): lag = 0, distance from k=+1 is |-1| = 1 -> u[1]!
# Check n = 25 (frame 89): lag = +1, distance from k=+1 is |2 - 1| = 1 -> u[1]!
# Check n = 24 - m: distance is |-2m - 1| = 2m + 1 -> u[2m+1]!
# Check n = 25 + m: distance is |2(m+1) - 1| = 2m + 1 -> u[2m+1]!
u_odd = {}
for m in range(0, 12):
    v_m = (1.00 * y_p09[24 - m] - 0.90 * y_p10[24 - m]) * float(S_safe) / 0.10
    v_p = (1.00 * y_p09[25 + m] - 0.90 * y_p10[25 + m]) * float(S_safe) / 0.10
    u_odd[2*m + 1] = 0.5 * (v_p + v_m)

u_xray = [u_even[k] if k % 2 == 0 else u_odd[k] for k in range(25)]
print(f"  EXACT OS1_HALF[0..24] FROM HARD-CLIP X-RAY (DC sum = {u_xray[0] + 2*sum(u_xray[1:]):.10f}):")
for k in range(25):
    print(f"    u[{k:2d}] = {u_xray[k]:+.10f}f  /* {hex(f2u(f32(u_xray[k])))} */")

# Immediately test u_xray on flavor=0 os=1 impulse=0.5!
y_os_05 = run_imp_os(0.5)
filt = array.array("f", [f32(u_xray[abs(i - 24)]) for i in range(49)])
os_in = array.array("f", [0.0]*(48 + 1024))
os_in[48 + 2*64] = f32(2.0 * f32(0.5 * S_safe))
os_mid = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_in), len(os_in), as_f32_ptr(filt), 49, as_f32_ptr(os_mid), 1024)
os_mid2 = array.array("f", [0.0]*48 + list(os_mid))
os_out = array.array("f", [0.0]*1024)
prim.mac_conv_vdsp(as_f32_ptr(os_mid2), len(os_mid2), as_f32_ptr(filt), 49, as_f32_ptr(os_out), 1024)
inv_s = f32(1.0 / S_safe)
pred_05 = [f32(os_out[2*i] * inv_s) for i in range(64, 113)]
c_os = oracle.compare_f32(array.array("f", y_os_05), array.array("f", pred_05))
print(f"  X-ray OS1_HALF on flavor=0 impulse=0.5 (frames 64..112): {oracle.fmt_cmp('', c_os)}")
