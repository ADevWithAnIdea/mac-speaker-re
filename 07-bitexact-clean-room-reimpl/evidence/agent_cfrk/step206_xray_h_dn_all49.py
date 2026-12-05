import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)
cl = u2f(0x403dc28f)
f_clip = cl * (c1 - c3 * cl * cl)
sf = 1.0 + 1e-6

box = "ControlFreakHF"
ov1 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 20.0), (box, 19, 0.0)]

def run_sig(vals):
    x = array.array("f", [0.0]*(2*512))
    for k, v in enumerate(vals): x[2*(100+k)] = v
    y = oracle.run_box(box, x, 2, block_size=512, overrides=ov1)
    return [y[2*(100+m)] for m in range(60)]

# 1. Extract ALL 25 EVEN taps of h_dn[0, 2, ..., 48] using single impulse A = 1.0, 2.0, 5.0!
y1 = run_sig([1.0])
y2 = run_sig([2.0])
y5 = run_sig([5.0])
# For unclipped A: y(A) = L*A - C*A^3
# y(1) = L - C, y(2) = 2L - 8C -> 6C = 2*y(1) - y(2), L = y(1) + C
L_s = [0.0]*60; C_s = [0.0]*60
for m in range(60):
    C_s[m] = (2.0*y1[m] - y2[m]) / 6.0
    L_s[m] = y1[m] + C_s[m]
# Unclipped cubic prediction at A = 5.0:
# Residual d[m] = y5[m] - (5*L[m] - 125*C[m]) = ((f_clip - f_cub(z224)) / sf) * h_dn[2*m - 24]!
# Wait: at z224 = 2 * 5.0 * sf * h_up[24], let's first bisect h_up[24] using A around 3.95333!
lo, hi = 3.9532, 3.9535
for _ in range(30):
    mid = 0.5 * (lo + hi)
    ym = run_sig([mid])
    pred = L_s[24]*mid - C_s[24]*(mid**3)
    if abs(ym[24] - pred) > 1e-6:
        hi = mid
    else:
        lo = mid
A_clip = 0.5 * (lo + hi)
h_up_24 = cl / (2.0 * A_clip * sf)
print(f"Bisected A_clip = {A_clip:.9f} -> h_up[24] = {h_up_24:.10f} (0x{f2u(h_up_24):08x})")

z224 = 2.0 * 5.0 * sf * h_up_24
delta_v_even = (f_clip - (c1*z224 - c3*(z224**3))) / sf
print(f"z224 = {z224:.9f}, delta_v_even = {delta_v_even:.9f}")

h_dn = [0.0]*49
print("\n=== ALL 25 EVEN TAPS h_dn[2j] (j=0..24) ===")
for j in range(25):
    m = 12 + j  # 2*m - 24 = 2*j -> y5[12+j]
    res = y5[m] - (5.0*L_s[m] - 125.0*C_s[m])
    h_dn[2*j] = res / delta_v_even
for j in range(13):
    a, b = h_dn[2*j], h_dn[48-2*j]
    print(f"  k={2*j:2d}: {a:+.10f} ({f2u(a):08x}) | k={48-2*j:2d}: {b:+.10f} ({f2u(b):08x}) | diff={a-b:+.2e}")

# 2. Extract ALL 24 ODD taps of h_dn[1, 3, ..., 47] using 2-sample pulse [A, A] at A = 1.0, 2.0, 2.8!
w1 = run_sig([1.0, 1.0])
w2 = run_sig([2.0, 2.0])
w28 = run_sig([2.8, 2.8])
Lw = [0.0]*60; Cw = [0.0]*60
for m in range(60):
    Cw[m] = (2.0*w1[m] - w2[m]) / 6.0
    Lw[m] = w1[m] + Cw[m]
# Bisect clip threshold for [A, A] at z[225] = 2 * A * sf * (h_up[25] + h_up[23])!
lo, hi = 2.541, 2.542
for _ in range(30):
    mid = 0.5 * (lo + hi)
    ym = run_sig([mid, mid])
    pred = Lw[25]*mid - Cw[25]*(mid**3)
    if abs(ym[25] - pred) > 1e-6:
        hi = mid
    else:
        lo = mid
A_clip_odd = 0.5 * (lo + hi)
h_up_23_25_avg = cl / (4.0 * A_clip_odd * sf)
print(f"\nBisected A_clip_odd = {A_clip_odd:.9f} -> 0.5*(h_up[23]+h_up[25]) = {h_up_23_25_avg:.10f} (0x{f2u(h_up_23_25_avg):08x})")

z225 = 4.0 * 2.8 * sf * h_up_23_25_avg
delta_v_odd = (f_clip - (c1*z225 - c3*(z225**3))) / sf
print(f"z225 = {z225:.9f}, delta_v_odd = {delta_v_odd:.9f}")

# For z[225] clipped: y[n] = sum_k h_dn[k] * z[2n - k] -> 2n - k = 225 -> k = 2n - 225 (odd!)
# Wait: n = 100 + m -> 200 + 2m - k = 225 -> k = 2m - 25!
# For k = 2j + 1 (j=0..23): 2m - 25 = 2j + 1 -> m = 13 + j!
print("\n=== ALL 24 ODD TAPS h_dn[2j+1] (j=0..23) ===")
for j in range(24):
    m = 13 + j
    res = w28[m] - (2.8*Lw[m] - (2.8**3)*Cw[m])
    h_dn[2*j+1] = res / delta_v_odd
for j in range(12):
    a, b = h_dn[2*j+1], h_dn[47-2*j]
    print(f"  k={2*j+1:2d}: {a:+.10f} ({f2u(a):08x}) | k={47-2*j:2d}: {b:+.10f} ({f2u(b):08x}) | diff={a-b:+.2e}")

print(f"\nSum(h_dn) = {sum(h_dn):.10f} | Sum(even)={sum(h_dn[0::2]):.10f} | Sum(odd)={sum(h_dn[1::2]):.10f}")
# Compare against flav=0 y[100..148] assuming h_up == h_dn!
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 19, 0.0)]
x0 = array.array("f", [0.0]*(2*512)); x0[2*100] = 1.0
yo0 = oracle.run_box(box, x0, 2, block_size=512, overrides=ov0)
errs = []
for m in range(49):
    s = 0.0
    for k in range(49):
        j = 2*m - k
        if 0 <= j < 49: s += 2.0 * h_dn[k] * h_dn[j]
    errs.append(s - yo0[2*(100+m)])
print(f"Autocorrelation 2*(h_dn * h_dn) vs flav=0 oracle: max_err = {max(abs(e) for e in errs):.3e}")
