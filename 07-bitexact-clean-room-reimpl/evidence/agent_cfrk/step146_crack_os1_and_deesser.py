import array, ctypes, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("================ 1. Identify exact window of 49-tap 2x OS FIR ================")
OS1_HALF = [
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
]

def bessel_i0(x):
    s = 1.0
    term = 1.0
    for k in range(1, 50):
        term *= (x * 0.5 / k) ** 2
        s += term
        if term < 1e-18 * s: break
    return s

# Compute w_obs[n] = OS1_HALF[n] / (0.375 * sin(0.375*pi*n) / (0.375*pi*n)) normalized so w[0] = 1
g0 = OS1_HALF[0] / 0.375
print(f"g0 = OS1_HALF[0] / 0.375 = {g0:.12f}")
w_obs = {}
for n in range(1, 24):
    if n % 8 == 0: continue
    sinc = math.sin(0.375 * math.pi * n) / (math.pi * n)
    w_obs[n] = OS1_HALF[n] / (sinc * g0)

# Fit Kaiser beta on w_obs!
best_beta, best_err = 0.0, 1e9
for b1000 in range(6000, 11000):
    beta = b1000 / 1000.0
    i0b = bessel_i0(beta)
    err = max(abs(bessel_i0(beta * math.sqrt(1.0 - (n / 24.0)**2)) / i0b - w_obs[n]) for n in w_obs)
    if err < best_err:
        best_err, best_beta = err, beta
# Refine beta
lo, hi = best_beta - 0.01, best_beta + 0.01
for _ in range(40):
    m1 = lo + (hi - lo) / 3.0
    m2 = hi - (hi - lo) / 3.0
    e1 = max(abs(bessel_i0(m1 * math.sqrt(1.0 - (n / 24.0)**2)) / bessel_i0(m1) - w_obs[n]) for n in w_obs)
    e2 = max(abs(bessel_i0(m2 * math.sqrt(1.0 - (n / 24.0)**2)) / bessel_i0(m2) - w_obs[n]) for n in w_obs)
    if e1 < e2: hi = m2
    else: lo = m1
beta = 0.5 * (lo + hi)
i0b = bessel_i0(beta)
err_k = max(abs(bessel_i0(beta * math.sqrt(1.0 - (n / 24.0)**2)) / i0b - w_obs[n]) for n in w_obs)
print(f"Best Kaiser(N=49, M=24): beta = {beta:.8f}, max_w_err = {err_k:.3e}, 1/I0(beta) = {1/i0b:.8e}")

# Also test Blackman, exact Blackman, Blackman-Harris, Nuttall, Blackman-Nuttall, Hann, Hamming, Gaussian!
for wname, wfn in [
    ("Blackman (0.42/0.5/0.08)", lambda n: 0.42 + 0.5*math.cos(math.pi*n/24) + 0.08*math.cos(2*math.pi*n/24)),
    ("Exact Blackman", lambda n: (7938 + 9240*math.cos(math.pi*n/24) + 1430*math.cos(2*math.pi*n/24))/18608),
    ("4-term Blackman-Harris", lambda n: 0.35875 + 0.48829*math.cos(math.pi*n/24) + 0.14128*math.cos(2*math.pi*n/24) + 0.01168*math.cos(3*math.pi*n/24)),
    ("Blackman-Nuttall", lambda n: 0.3635819 + 0.4891775*math.cos(math.pi*n/24) + 0.1365995*math.cos(2*math.pi*n/24) + 0.0106411*math.cos(3*math.pi*n/24)),
    ("Nuttall", lambda n: 0.355768 + 0.487396*math.cos(math.pi*n/24) + 0.144232*math.cos(2*math.pi*n/24) + 0.012604*math.cos(3*math.pi*n/24)),
]:
    e = max(abs(wfn(n) - w_obs[n]) for n in w_obs)
    print(f"  {wname:28s}: max_w_err = {e:.3e}, w(24) = {wfn(24):.8e}")

# Check y[100] = 0x000673d4!
y100 = u2f(0x000673d4)
u24_from_y100 = math.sqrt(y100 / 2.0)
print(f"\ny[100] = {y100:.10e} -> |u[24]| = sqrt(y[100]/2) = {u24_from_y100:.10e}")
# Check Kaiser(beta) * sin(9*pi)/(24*pi):
u24_k = (math.sin(0.375 * math.pi * 24) / (math.pi * 24)) * (1.0 / i0b)
print(f"Kaiser(beta={beta:.4f}) * sin(9pi)/(24pi) = {u24_k:.10e}  (ratio = {u24_from_y100 / abs(u24_k):.6f})")
# Check with float32 sinf(9 * M_PI_F)!
pi_f = struct.unpack("<f", struct.pack("<f", math.pi))[0]
print(f"sin(0.375 * pi_f * 24) / (pi_f * 24) * 1/I0 = {(math.sin(0.375*pi_f*24)/(pi_f*24))/i0b:.10e}")

# Check Kaiser with M = 24 vs M = 25 (i.e. N=49 vs N=51 truncated)!
for M in [24.0, 24.5, 25.0]:
    lo, hi = 4.0, 12.0
    for _ in range(40):
        m1 = lo + (hi - lo) / 3.0; m2 = hi - (hi - lo) / 3.0
        e1 = max(abs(bessel_i0(m1 * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(m1) - w_obs[n]) for n in w_obs)
        e2 = max(abs(bessel_i0(m2 * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(m2) - w_obs[n]) for n in w_obs)
        if e1 < e2: hi = m2
        else: lo = m1
    b = 0.5 * (lo + hi)
    e = max(abs(bessel_i0(b * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(b) - w_obs[n]) for n in w_obs)
    print(f"  Kaiser M={M:4.1f}: beta={b:.8f}  max_w_err={e:.3e}")

# Print w_obs[n] vs Kaiser(beta) for all n
print("\n  n   w_obs[n]       kaiser(M=24)   diff")
for n in sorted(w_obs):
    wk = bessel_i0(beta * math.sqrt(1.0 - (n / 24.0)**2)) / i0b
    print(f"  {n:2d}  {w_obs[n]:.10f}  {wk:.10f}  {w_obs[n]-wk:+.3e}")
