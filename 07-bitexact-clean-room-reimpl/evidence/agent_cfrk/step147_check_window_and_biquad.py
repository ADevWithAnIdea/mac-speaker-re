import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

OS1_HALF = [
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
]
g0 = OS1_HALF[0] / 0.375
w_obs = {}
for n in range(1, 24):
    if n % 8 == 0: continue
    sinc = math.sin(0.375 * math.pi * n) / (math.pi * n)
    w_obs[n] = OS1_HALF[n] / (sinc * g0)
# Also w_obs[24] from y[100] = 0x000673d4!
y100 = struct.unpack("<f", struct.pack("<I", 0x000673d4))[0]
u24 = math.sqrt(y100 / 2.0)
w24 = u24 / (abs(math.sin(0.375 * math.pi * 24) / (math.pi * 24)) * g0)
print(f"w_obs[24] from y[100] = {w24:.10f}")

def bessel_i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 60):
        term *= (x * 0.5 / k) ** 2
        s += term
        if term < 1e-18 * s: break
    return s

print("\n=== 1. Sweep Kaiser M = 25.0..28.0 ===")
for M10 in range(250, 276):
    M = M10 / 10.0
    lo, hi = 8.0, 16.0
    for _ in range(40):
        m1 = lo + (hi - lo) / 3.0; m2 = hi - (hi - lo) / 3.0
        e1 = max(abs(bessel_i0(m1 * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(m1) - w_obs[n]) for n in w_obs)
        e2 = max(abs(bessel_i0(m2 * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(m2) - w_obs[n]) for n in w_obs)
        if e1 < e2: hi = m2
        else: lo = m1
    b = 0.5 * (lo + hi)
    e = max(abs(bessel_i0(b * math.sqrt(1.0 - (n / M)**2)) / bessel_i0(b) - w_obs[n]) for n in w_obs)
    w24_k = bessel_i0(b * math.sqrt(1.0 - (24.0 / M)**2)) / bessel_i0(b)
    if e < 5e-4:
        print(f"  Kaiser M={M:4.1f}: beta={b:.8f}  max_w_err={e:.3e}  w(24)={w24_k:.8f} (obs={w24:.8f})")

print("\n=== 2. Test cos^p(pi*n/(2*M)), Hann^p, Gaussian, Tukey, Nuttall-variant ===")
for M in [24.0, 24.5, 25.0, 25.5, 26.0]:
    # Fit p for cos(pi*n/(2*M))^p
    p = math.log(w_obs[12]) / math.log(math.cos(math.pi * 12 / (2 * M)))
    e = max(abs(math.cos(math.pi * n / (2 * M))**p - w_obs[n]) for n in w_obs)
    print(f"  cos(pi*n/(2*{M}))^{p:.4f}: max_w_err={e:.3e}")

# Fit general 3-term, 4-term, 5-term cosine sum a0 + a1*cos(pi*n/M) + a2*cos(2*pi*n/M) + a3*cos(3*pi*n/M) for M=24, 24.5, 25!
for M in [24.0, 24.5, 25.0]:
    for K in [3, 4, 5]:
        # OLS fit
        ns = sorted(w_obs)
        A = [[0.0]*K for _ in range(K)]
        b = [0.0]*K
        for n in ns:
            row = [math.cos(k * math.pi * n / M) for k in range(K)]
            for i in range(K):
                b[i] += row[i] * w_obs[n]
                for j in range(K): A[i][j] += row[i] * row[j]
        for i in range(K):
            piv = max(range(i, K), key=lambda r: abs(A[r][i]))
            A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
            for r in range(i+1, K):
                f = A[r][i] / A[i][i]
                for c in range(i, K): A[r][c] -= f * A[i][c]
                b[r] -= f * b[i]
        coef = [0.0]*K
        for i in range(K-1, -1, -1):
            coef[i] = (b[i] - sum(A[i][c]*coef[c] for c in range(i+1, K))) / A[i][i]
        e = max(abs(sum(coef[k]*math.cos(k*math.pi*n/M) for k in range(K)) - w_obs[n]) for n in ns)
        w24_c = sum(coef[k]*math.cos(k*math.pi*24/M) for k in range(K))
        if e < 1e-4:
            print(f"  CosSum(M={M}, K={K}): max_w_err={e:.3e} w(24)={w24_c:.8f} coefs={[round(c,7) for c in coef]}")
