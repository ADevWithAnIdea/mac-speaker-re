import math, struct, sys, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# Bessel I0
def i0(x):
    s = 1.0; t = 1.0; x2 = 0.25 * x * x
    for k in range(1, 40):
        t *= x2 / (k * k)
        s += t
        if t < 1e-18 * s: break
    return s

OS1 = [
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
]

# Compute implied window w_obs[n] = OS1[n] / (0.375 * sinc(0.375 * n)) for n where sinc != 0 (i.e. n % 8 != 0 for n > 0)
print("=== Implied window w_obs[n] (normalized to w[0]=1) ===")
w_obs = {}
for n in range(24):
    if n == 0:
        w_obs[0] = OS1[0] / 0.375
    elif n % 8 != 0:
        sc = math.sin(math.pi * 0.375 * n) / (math.pi * n)
        w_obs[n] = OS1[n] / sc
print("w_obs[0..7]  =", [round(w_obs[n], 8) for n in range(8)])
print("w_obs[9..15] =", [round(w_obs[n], 8) for n in range(9, 16)])
print("w_obs[17..23]=", [round(w_obs[n], 8) for n in range(17, 24)])

# Also check DC gain of 2*h_even and 2*h_odd!
s_even = OS1[0] + 2.0 * sum(OS1[2*k] for k in range(1, 13))
s_odd  = 2.0 * sum(OS1[2*k+1] for k in range(12))
print(f"Sum(h_even)={s_even:.10f} (2x={2*s_even:.10f}), Sum(h_odd)={s_odd:.10f} (2x={2*s_odd:.10f}), Sum(h)={s_even+s_odd:.10f}")

# Check standard windows at N=49 (M=24), N=51 (M=25), and Kaiser(beta, M)!
# 1. Blackman-Harris (4-term exact): 0.35875, 0.48829, 0.14128, 0.01168
# 2. Nuttall: 0.355768, 0.487396, 0.144232, 0.012604
# 3. Blackman-Nuttall: 0.3635819, 0.4891775, 0.1365995, 0.0106411
# 4. Exact Blackman: 7938/18608, 9240/18608, 1430/18608
# 5. Kaiser(beta) with M=24, 24.5, 25, 25.5
# 6. Gaussian: exp(-0.5 * (n / sigma)^2)
# 7. Dolph-Chebyshev?
def test_win(name, wf):
    # Scale by w_obs[0] / wf(0) or 1.0
    errs = [abs(wf(n) - w_obs[n]) for n in w_obs]
    print(f"  {name:34s}: max_err={max(errs):.3e} | w(23)={wf(23):.6f} (obs {w_obs[23]:.6f}) w(24)={wf(24):.6f}")

for M in [24.0, 24.5, 25.0]:
    test_win(f"Blackman-Harris M={M}", lambda n, M=M: 0.35875 + 0.48829*math.cos(math.pi*n/M) + 0.14128*math.cos(2*math.pi*n/M) + 0.01168*math.cos(3*math.pi*n/M))
    test_win(f"Nuttall M={M}",         lambda n, M=M: 0.355768 + 0.487396*math.cos(math.pi*n/M) + 0.144232*math.cos(2*math.pi*n/M) + 0.012604*math.cos(3*math.pi*n/M))
    test_win(f"Blackman-Nuttall M={M}",lambda n, M=M: 0.3635819 + 0.4891775*math.cos(math.pi*n/M) + 0.1365995*math.cos(2*math.pi*n/M) + 0.0106411*math.cos(3*math.pi*n/M))

# Check Gaussian!
# log(w_obs[n]) / n^2 should be constant if Gaussian!
print("\nCheck Gaussian: -log(w_obs[n]) / n^2:")
for n in [1, 2, 3, 5, 7, 10, 15, 20, 23]:
    print(f"  n={n:2d}: -ln(w)/n^2 = {-math.log(w_obs[n])/(n*n):.8f}")

# Check Kaiser(beta, M=24, 24.5, 25, 25.3, 25.5, 26)
for M in [24.0, 24.5, 25.0, 25.3, 25.5, 26.0]:
    best = (1e9, 0)
    for bi in range(60, 150):
        beta = bi * 0.1
        e = max(abs(i0(beta*math.sqrt(max(0.0, 1.0-(n/M)**2)))/i0(beta) - w_obs[n]) for n in w_obs)
        if e < best[0]: best = (e, beta)
    b = best[1]
    w24 = i0(b*math.sqrt(max(0.0, 1.0-(24.0/M)**2)))/i0(b)
    print(f"  Kaiser M={M:4.1f} beta={b:4.1f}: max_err={best[0]:.3e} | w(24)={w24:.6f} (target ~0.001178)")

# Check Kaiser WITH normalization to Sum(h) = 1.0!
# WAIT A SECOND! What if h[n] = (0.375 * sinc(0.375*n) * w[n]) / Sum(h)??
# Wait: earlier s_even + s_odd = 0.99999999! Let's check!
# Check EXACTLY h_up vs h_dn using flav=1 A=100.0 (all taps hard-clipped to +-f_clip)!
# Wait: even better! Use A=4.5 and A=4.5+0.01 (ONLY k=24 clipped!) to extract h_dn[0..48] DIRECTLY!
box = "ControlFreakHF"
ov1 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 20.0), (box, 19, 0.0)]
# Wait: at A = 4.5, S_det on unit impulse is 1.0!
# Compare A=1.0 vs A=4.5 vs A=4.501 -> wait, at A=4.5, z[224] is clipped, z[223]=2.625 is NOT clipped!
# Actually, let's check if A=10.0 vs A=10.01 clips k=23,24,25...
# EVEN CLEANER: Put a 2-sample signal? No, with A=4.5 we can just compare oracle y[100..148] with our model
# when we change OS1[0] from 0.37499817 to 0.37500000!
# First check what DC=1.0 gives on flav=0 (gives Sum(h_even)*Sum(h_odd) etc.!)
xdc = array.array("f", [1.0]*(2*512))
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 19, 0.0)]
ydc = oracle.run_box(box, xdc, 2, block_size=512, overrides=ov0)
print(f"\nflav=0 DC=1.0 steady-state y[300] = {ydc[2*300]:.10f} ({f2u(ydc[2*300]):08x})")
# Check alternating +1, -1 (Nyquist 24 kHz)!
xny = array.array("f", [1.0 if (i//2)%2==0 else -1.0 for i in range(2*512)])
yny = oracle.run_box(box, xny, 2, block_size=512, overrides=ov0)
print(f"flav=0 Nyquist steady-state y[300] = {yny[2*300]:.10f} ({f2u(yny[2*300]):08x})")
