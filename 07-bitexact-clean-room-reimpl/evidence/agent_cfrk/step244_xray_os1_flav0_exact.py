"""Clean-room 0-ULP X-ray of ALL 49 taps of h_dn and h_up using sat_flavor=0 (hard clip at +-1)."""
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
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 20.0), (box, 19, 0.0)]
sf = u2f(0x3f800008)  # 1.0f + 1e-6f (D stays >= -30? Wait: check!)
# Wait: on a single impulse at frame 100 in block 0, D starts at 0 -> after blk 0 D = (1-r)*d_blk > -12.14 > -30 -> s_db = 0 -> sf = 1+1e-6f EXACTLY!

def run_sig(vals, bs=512):
    x = array.array("f", [0.0] * (2 * 512))
    for k, v in enumerate(vals):
        x[2 * (100 + k)] = v
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov0)
    return [y[2 * (100 + m)] for m in range(60)]

# 1. Bisect exact clip threshold A_e for single impulse [A] (where 2*A*sf*h_up[24] == 1.0!)
# Use bs=1 so vDSP_conv uses scalar loop (ZERO Winograd noise!)
y1_bs1 = run_sig([1.0], bs=1)
lo, hi = 1.333, 1.334
for _ in range(32):
    mid = 0.5 * (lo + hi)
    ym = run_sig([mid], bs=1)
    if abs(ym[24] - mid * y1_bs1[24]) > 1e-6:
        hi = mid
    else:
        lo = mid
A_e = 0.5 * (lo + hi)
h_up_24 = 1.0 / (2.0 * A_e * sf)
print(f"Exact A_e = {A_e:.10f} -> h_up[24] = {h_up_24:.10f} (0x{f2u(h_up_24):08x})")

# Extract ALL 25 EVEN taps h_dn[0,2,...,48] using bs=1 with A=1.65 (2*1.65*h[24]=1.2375>1, 2*1.65*h[23]=0.962<1!)
y165 = run_sig([1.65], bs=1)
z224 = 2.0 * 1.65 * sf * h_up_24
delta_e = (1.0 - z224) / sf
h_dn = [0.0] * 49
for j in range(25):
    m = 12 + j
    h_dn[2 * j] = (y165[m] - 1.65 * y1_bs1[m]) / delta_e

# 2. Bisect exact clip threshold A_o for [A, A] (where 2*A*sf*(h_up[23]+h_up[25]) == 1.0!)
w05 = run_sig([0.5, 0.5], bs=1)
lo, hi = 0.857, 0.858
for _ in range(32):
    mid = 0.5 * (lo + hi)
    ym = run_sig([mid, mid], bs=1)
    if abs(ym[25] - (mid / 0.5) * w05[25]) > 1e-6:
        hi = mid
    else:
        lo = mid
A_o = 0.5 * (lo + hi)
h_up_23_25 = 1.0 / (4.0 * A_o * sf)
print(f"Exact A_o = {A_o:.10f} -> 0.5*(h_up[23]+h_up[25]) = {h_up_23_25:.10f} (0x{f2u(h_up_23_25):08x})")

# Extract ALL 24 ODD taps h_dn[1,3,...,47] using bs=1 with [1.0, 1.0] (2*1.0*0.5833=1.1666>1, 2*1.0*(0.375+0.1089)=0.9677<1!)
w10 = run_sig([1.0, 1.0], bs=1)
z225 = 4.0 * 1.0 * sf * h_up_23_25
delta_o = (1.0 - z225) / sf
for j in range(24):
    m = 13 + j
    h_dn[2 * j + 1] = (w10[m] - 2.0 * w05[m]) / delta_o

print("\n=== ALL 49 TAPS h_dn[0..48] (flav=0, bs=1) ===")
for k in range(25):
    a, b = h_dn[k], h_dn[48 - k]
    ua, ub = f2u(a), f2u(b)
    print(f"  k={k:2d}: {a:+.10f} (0x{ua:08x}) | k={48-k:2d}: {b:+.10f} (0x{ub:08x}) | du={ua-ub:+d} diff={a-b:+.2e}")

print(f"\nSum(h_dn)={sum(h_dn):.10f}  Sum(even)={sum(h_dn[0::2]):.10f}  Sum(odd)={sum(h_dn[1::2]):.10f}")

# Check autocorrelation 2*(h_dn * h_dn) against y1_bs1!
max_e = 0.0
for m in range(49):
    s = 0.0
    for k in range(49):
        j = 2 * m - k
        if 0 <= j < 49:
            s += 2.0 * h_dn[k] * h_dn[j]
    e = abs(s - y1_bs1[m])
    if e > max_e:
        max_e = e
print(f"Autocorrelation vs y1_bs1: max_err = {max_e:.3e}")

# Also check h_dn[24] vs h_up[24] and h_dn[23] vs h_up[23]!
print(f"h_up[24] - h_dn[24] = {h_up_24 - h_dn[24]:+.3e} (0x{f2u(h_up_24):08x} vs 0x{f2u(h_dn[24]):08x})")
print(f"h_up[23] - h_dn[23] = {h_up_23_25 - 0.5*(h_dn[23]+h_dn[25]):+.3e} (0x{f2u(h_up_23_25):08x} vs 0x{f2u(h_dn[23]):08x})")
