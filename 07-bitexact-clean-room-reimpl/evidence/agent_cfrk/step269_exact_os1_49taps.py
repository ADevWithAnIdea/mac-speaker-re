"""Exact 0-ULP extraction of all 49 float32 taps of 2x OS FIR using two-point flav=0 clip cancellation."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]

def u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]

box = "ControlFreakHF"
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 40.0), (box, 19, 0.0)]
sf = u2f(0x3f800008)  # 1.0f + 1e-6f

def run_sig(vals, bs=1):
    x = array.array("f", [0.0] * (2 * 200))
    for k, v in enumerate(vals):
        x[2 * (100 + k)] = v
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov0)
    return [y[2 * (100 + m)] for m in range(60)]

# 1. Even taps: A0=1.0 (unclipped), A1=1.40, A2=1.68 (only z[224] clips! 2*1.68*0.29165=0.980 < 1.0!)
y0 = run_sig([1.0], bs=1)
y1 = run_sig([1.40], bs=1)
y2 = run_sig([1.68], bs=1)

# r(A)[m] = y(A)[m] - A * y0[m] = ((1.0 - 2*A*sf*h_up[24]) / sf) * h_dn[2*(m-12)]
# At m=24 (largest tap): r2 / r1 = (1 - 2*1.68*sf*h24) / (1 - 2*1.40*sf*h24)
# => r2 - 2.80*sf*h24*r2 = r1 - 3.36*sf*h24*r1
# => h24 = (r2 - r1) / (sf * (2.80*r2 - 3.36*r1))
r1_24 = y1[24] - 1.40 * y0[24]
r2_24 = y2[24] - 1.68 * y0[24]
h_up_24 = (r2_24 - r1_24) / (sf * (2.80 * r2_24 - 3.36 * r1_24))
print(f"Two-point h_up[24] = {h_up_24:.11f} (0x{f2u(h_up_24):08x})")

# Exact bisection check with ZERO threshold (exact float32 diff > 1e-9!)
# Wait: at A = 1/(2*sf*h_up_24), find exact float32 A_clip where y[24] starts deviating!
# Actually check r2[m] - r1[m] = -2*(1.68-1.40)*h_up_24 * h_dn[2*(m-12)]!
# Even better: use r2[m] directly with delta2 = (1.0 - 2*1.68*sf*h_up_24)/sf (larger lever arm = -0.26!)
delta_e = (1.0 - 2.0 * 1.68 * sf * h_up_24) / sf
h_dn = [0.0] * 49
for j in range(25):
    m = 12 + j
    h_dn[2 * j] = (y2[m] - 1.68 * y0[m]) / delta_e

# 2. Odd taps: [A, A] at A0=0.5 (unclipped), A1=0.90, A2=1.02 (2*1.02*(0.375+0.10887)=0.987 < 1.0, z[225]=2*1.02*0.5833=1.190!)
w0 = run_sig([0.5, 0.5], bs=1)
w1 = run_sig([0.90, 0.90], bs=1)
w2 = run_sig([1.02, 1.02], bs=1)
rw1 = w1[25] - (0.90 / 0.5) * w0[25]
rw2 = w2[25] - (1.02 / 0.5) * w0[25]
# z[225] = 2 * A * sf * (h_up[23] + h_up[25]) = 4 * A * sf * h23_avg
h23_avg = (rw2 - rw1) / (sf * (4.0 * 0.90 * rw2 - 4.0 * 1.02 * rw1))
print(f"Two-point h_up[23,25]_avg = {h23_avg:.11f} (0x{f2u(h23_avg):08x})")
delta_o = (1.0 - 4.0 * 1.02 * sf * h23_avg) / sf
for j in range(24):
    m = 13 + j
    h_dn[2 * j + 1] = (w2[m] - (1.02 / 0.5) * w0[m]) / delta_o

print("\n=== ALL 49 TAPS h_dn[0..48] (two-point flav=0, bs=1) ===")
for k in range(25):
    a, b = h_dn[k], h_dn[48 - k]
    ua, ub = f2u(a), f2u(b)
    print(f"  k={k:2d}: {a:+.10f} (0x{ua:08x}) | k={48-k:2d}: {b:+.10f} (0x{ub:08x}) | du={ua-ub:+4d}")

print(f"\nSum(h_dn)={sum(h_dn):.10f}  Sum(even)={sum(h_dn[0::2]):.10f}  Sum(odd)={sum(h_dn[1::2]):.10f}")
print(f"h_up[24] - h_dn[24] = {h_up_24 - h_dn[24]:+.3e}")
print(f"h_up[23] - h_dn[23] = {h23_avg - 0.5*(h_dn[23]+h_dn[25]):+.3e}")

# Verify autocorrelation 2*(h_dn * h_dn) vs y0 (unclipped bs=1 impulse response)!
max_e = 0.0
for m in range(49):
    s = 0.0
    for k in range(49):
        j = 2 * m - k
        if 0 <= j < 49:
            s += 2.0 * h_dn[k] * h_dn[j]
    e = abs(s - y0[m])
    if e > max_e:
        max_e = e
print(f"Autocorrelation 2*(h_dn*h_dn) vs y0: max_err = {max_e:.3e}")

# Now ALSO check y0[0] = 2 * h[0]^2!
print(f"y0[0] = {y0[0]:.6e} (0x{f2u(y0[0]):08x}), y0[48] = {y0[48]:.6e} (0x{f2u(y0[48]):08x})")
print(f"y0[1] = {y0[1]:.6e} (0x{f2u(y0[1]):08x}), y0[47] = {y0[47]:.6e} (0x{f2u(y0[47]):08x})")

# Save exact float32 symmetric taps h_sym[0..48] (taking average of k and 48-k, with h[0]=sqrt(y0[0]/2))
h_sym = [0.5 * (h_dn[k] + h_dn[48 - k]) for k in range(49)]
h_sym[0] = h_sym[48] = math.sqrt(abs(y0[0]) / 2.0)
# Print normalized window w[n] for n=0..24
print("\n=== Exact window weights w[0..24] ===")
for n in range(25):
    if n == 0:
        w = 1.0
    elif n % 8 == 0:
        if n == 24:
            w = h_sym[0] / (abs(math.sin(math.pi * 0.375 * 24) / (math.pi * 24)) * (h_sym[24] / 0.375))
        else:
            w = float("nan")
    else:
        sc = math.sin(math.pi * 0.375 * n) / (math.pi * n)
        w = (h_sym[24 + n] / sc) / (h_sym[24] / 0.375)
    print(f"  n={n:2d}: h={h_sym[24+n]:+.10f} (0x{f2u(h_sym[24+n]):08x})  w={w:.10f}")
