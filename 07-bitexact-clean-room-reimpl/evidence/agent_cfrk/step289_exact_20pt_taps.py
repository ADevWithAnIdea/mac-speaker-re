"""High-leverage multi-point flav=0 clip X-ray to pin all 49 OS1 taps to ~1 ULP."""
import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
box = "ControlFreakHF"
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 17, 40.0), (box, 19, 0.0)]
sf = u2f(0x3f800008)  # 1.0f + 1e-6f

def run_sig(vals, bs=1):
    x = array.array("f", [0.0] * (2 * 200))
    for k, v in enumerate(vals):
        x[2 * (100 + k)] = v
    y = oracle.run_box(box, x, 2, block_size=bs, overrides=ov0)
    return [y[2 * (100 + m)] for m in range(60)]

# 1. Even taps: single impulse x[100] = A.
# Unclipped ref A0 = 1.0 (peak z[24] = 2*0.375 = 0.75 < 1.0).
# For A in [1.34, 1.71], ONLY z[24] clips! (next largest is 2*0.29165*1.71 = 0.997 < 1.0!)
# Also test negative A in [-1.71, -1.34]! Wait: +A and -A double the leverage!
# r(A)[m] = y(A)[m] - A * y0[m] = ((sign(A)*1.0 - 2*A*sf*h24) / sf) * h_dn[2*(m-12)]
y0 = run_sig([1.0], bs=1)

# Fit linear slope of r(A)[m] vs A across A in [1.36, 1.40, ..., 1.70] (10 points)
# r(A)[m] = (1/sf)*h_dn[k] - 2*h24*h_dn[k] * A
# Look! The slope wrt A is c1[m] = -2 * h_up[24] * h_dn[k], and intercept is c0[m] = (1/sf) * h_dn[k]!
# Even better: r(+A)[m] - r(-A)[m] cancels any tiny offset? No, r(-A) = -r(+A).
As = [1.35 + 0.02 * i for i in range(19)]  # 1.35 .. 1.71
rs = [run_sig([A], bs=1) for A in As]

# Exact linear regression: r(A)[m] = c0[m] + c1[m] * A
nA = len(As)
sA = sum(As); sAA = sum(a*a for a in As)
denom = nA * sAA - sA * sA

h_dn = [0.0] * 49
# At m=24 (k=24): c1[24] / c0[24] = -2 * sf * h_up[24]
r24 = [rs[i][24] - As[i] * y0[24] for i in range(nA)]
sy = sum(r24); sAy = sum(As[i] * r24[i] for i in range(nA))
c0_24 = (sAA * sy - sA * sAy) / denom
c1_24 = (nA * sAy - sA * sy) / denom
h_up_24 = -c1_24 / (2.0 * sf * c0_24)
print(f"19-pt OLS h_up[24] = {h_up_24:.10f} (0x{f2u(h_up_24):08x}), h_dn[24] = {c0_24*sf:.10f} (0x{f2u(c0_24*sf):08x})")

# Use exact factor f(A) = (1.0 - 2*A*sf*h_up_24) / sf to fit h_dn[2*j] by OLS through origin!
fs = [(1.0 - 2.0 * A * sf * h_up_24) / sf for A in As]
sff = sum(f*f for f in fs)
for j in range(25):
    m = 12 + j
    rv = [rs[i][m] - As[i] * y0[m] for i in range(nA)]
    h_dn[2 * j] = sum(fs[i] * rv[i] for i in range(nA)) / sff

# 2. Odd taps: 2-sample symmetric pulse [A, A] at frames 100, 101!
# At 2x rate, odd sample between 100 and 101 is z_odd = 2*A*(h[23] + h[25]) = 4*A*0.291652 = 1.1666*A!
# Wait: next largest sample is even sample at 100/101: 2*A*(h[24] + h[22]) = 2*A*(0.375 + 0.10887) = 0.9677*A!
# So for A in [0.87, 1.03], ONLY THAT ONE ODD SAMPLE CLIPS!! (0.9677 * 1.03 = 0.9967 < 1.0!)
y0_odd = run_sig([0.5, 0.5], bs=1)  # peak = 0.583 < 1.0
y0_odd = [v * 2.0 for v in y0_odd]  # scaled to A=1.0
As_o = [0.87 + 0.01 * i for i in range(17)]  # 0.87 .. 1.03
rs_o = [run_sig([A, A], bs=1) for A in As_o]

# Check linearity at m=24 (k=23) and m=25 (k=25)
sAo = sum(As_o); sAAo = sum(a*a for a in As_o); deno = len(As_o)*sAAo - sAo*sAo
r24o = [rs_o[i][24] - As_o[i] * y0_odd[24] for i in range(len(As_o))]
syo = sum(r24o); sAyo = sum(As_o[i] * r24o[i] for i in range(len(As_o)))
c0_o = (sAAo * syo - sAo * sAyo) / deno
c1_o = (len(As_o) * sAyo - sAo * syo) / deno
h_up_23_avg = -c1_o / (4.0 * sf * c0_o)
print(f"17-pt OLS h_up[23,25]_avg = {h_up_23_avg:.10f} (0x{f2u(h_up_23_avg):08x}), h_dn[23] = {c0_o*sf:.10f} (0x{f2u(c0_o*sf):08x})")

fso = [(1.0 - 4.0 * A * sf * h_up_23_avg) / sf for A in As_o]
sffo = sum(f*f for f in fso)
for j in range(24):
    m = 13 + j  # k = 2*j + 1; let's verify index: z_odd clipped is at 2*100 + 25 = 225 -> out[m] gets hf[2*m - 25] -> wait m=24 -> 48-25=23! m=13 -> 26-25=1!
    rv = [rs_o[i][m] - As_o[i] * y0_odd[m] for i in range(len(As_o))]
    h_dn[2 * j + 1] = sum(fso[i] * rv[i] for i in range(len(As_o))) / sffo

# Override exact known edge k=0, 48 from sqrt(y0[0]/2)
h0_exact = math.sqrt(y0[0] / 2.0)
h_dn[0] = h0_exact; h_dn[48] = h0_exact

print("\n=== 19pt/17pt OLS h_dn[0..48] symmetry check ===")
max_asym = 0.0
for k in range(25):
    a, b = h_dn[k], h_dn[48 - k]
    ua, ub = f2u(a), f2u(b)
    du = int(ua) - int(ub)
    max_asym = max(max_asym, abs(a - b))
    print(f"  k={k:2d}: {a:+.10f} (0x{ua:08x}) | k={48-k:2d}: {b:+.10f} (0x{ub:08x}) | diff={a-b:+.2e} (du={du:+d})")
print(f"max_asym = {max_asym:.3e}, sum(h_dn) = {sum(h_dn):.10f}")

# Check autocorrelation vs y0[0..48]
max_ac = 0.0
for m in range(49):
    ac = 2.0 * sum(h_dn[k] * h_dn[2*m - k] for k in range(49) if 0 <= 2*m - k < 49)
    max_ac = max(max_ac, abs(ac - y0[m]))
print(f"Autocorrelation max_err vs y0 = {max_ac:.3e}")

# Save h_dn[0..48] as double binary for C
import array as arr
with open(f"{SCRATCH}/os1_hdn_49.f64", "wb") as f:
    arr.array("d", h_dn).tofile(f)
