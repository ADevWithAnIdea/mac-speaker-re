import math, struct, sys, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

OS1 = [
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
]

w_obs = {0: 1.0}
for n in range(1, 24):
    if n % 8 != 0:
        sc = math.sin(math.pi * 0.375 * n) / (math.pi * n)
        w_obs[n] = (OS1[n] / sc) / (OS1[0] / 0.375)
w_obs[24] = 0.00117749 # from y[100] = 0x000673d4!

def solve_ls(A, b):
    m = len(A[0])
    ATA = [[sum(A[r][i]*A[r][j] for r in range(len(A))) for j in range(m)] for i in range(m)]
    ATb = [sum(A[r][i]*b[r] for r in range(len(A))) for i in range(m)]
    for i in range(m):
        piv = max(range(i, m), key=lambda r: abs(ATA[r][i]))
        ATA[i], ATA[piv] = ATA[piv], ATA[i]; ATb[i], ATb[piv] = ATb[piv], ATb[i]
        for r in range(i+1, m):
            f = ATA[r][i] / ATA[i][i]
            for c in range(i, m): ATA[r][c] -= f * ATA[i][c]
            ATb[r] -= f * ATb[i]
    x = [0.0]*m
    for i in range(m-1, -1, -1):
        x[i] = (ATb[i] - sum(ATA[i][c]*x[c] for c in range(i+1, m))) / ATA[i][i]
    return x

ns = sorted(w_obs.keys())
b = [w_obs[n] for n in ns]
print("=== Cosine-sum window fits sum_{k=0..K-1} a_k cos(k*pi*n/M) ===")
for M in [24.0, 24.5, 25.0, 25.5, 26.0]:
    for K in [3, 4, 5]:
        A = [[math.cos(k * math.pi * n / M) for k in range(K)] for n in ns]
        coef = solve_ls(A, b)
        maxe = max(abs(sum(coef[k]*math.cos(k*math.pi*n/M) for k in range(K)) - w_obs[n]) for n in ns)
        if maxe < 1e-4:
            print(f"  M={M:4.1f} K={K}: max_err={maxe:.3e} coefs={[round(c, 8) for c in coef]}")

# Check Dolph-Chebyshev window for N=49!
# Dolph-Chebyshev W(f) = cos(48 * acos(beta * cos(pi*f))) -> IDFT gives w[n]!
print("\n=== Dolph-Chebyshev window N=49 (attenuation A dB) ===")
for att_db in [95, 100, 102, 105, 108, 110, 115, 120]:
    r = 10.0 ** (-att_db / 20.0)
    M = 48
    x0 = math.cosh(math.acosh(1.0 / r) / M)
    # W[k] = T_M(x0 * cos(pi*k/49))
    W = []
    for k in range(49):
        arg = x0 * math.cos(math.pi * k / 49.0)
        if abs(arg) <= 1.0: val = math.cos(M * math.acos(arg))
        else: val = math.cosh(M * math.acosh(abs(arg))) * (1.0 if arg > 0 else (-1.0)**M)
        W.append(val)
    # IDFT centered at n=0: w[n] = (1/49) * sum_k W[k] * cos(2*pi*k*n/49)
    wc = [sum(W[k]*math.cos(2*math.pi*k*n/49.0) for k in range(49)) for n in range(25)]
    wc = [v / wc[0] for v in wc]
    maxe = max(abs(wc[n] - w_obs[n]) for n in ns)
    print(f"  Cheb A={att_db:3d} dB: max_err={maxe:.3e} w(23)={wc[23]:.6f} (obs {w_obs[23]:.6f}) w(24)={wc[24]:.6f} (obs 0.001178)")

# Check Kaiser WITH M=24 AND exact beta (maybe sinc cutoff wasn't 0.375? No, n=8,16,24 are ZERO -> fc == 0.375 EXACTLY!)
# Wait: what about Raised-Cosine / Hann^p / Blackman^p / Kaiser(beta) with N=51 (dropped endpoints)?
# Check Kaiser M=25 (N=51, dropped k=0 and k=50!) vs Kaiser M=24!
# Wait: earlier M=25 gave max_err=1.86e-3!
# What about Tukey, Lanczos, Bartlett, Bohman, Parzen, Chebyshev, Ultraspherical, Saramaki, Remez?!
# Check DFT of OS1[0..24] (full 49-tap filter H(f) from 0..48 kHz!)
print("\n=== Frequency response H(f) of 49-tap OS1 filter (96 kHz rate) ===")
for fk in [0, 4, 8, 12, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 30, 34, 38, 42, 46, 48]:
    w = 2*math.pi*fk/96.0
    val = OS1[0] + 2.0 * sum(OS1[n]*math.cos(w*n) for n in range(1, 25))
    print(f"  f={fk:2d} kHz: H={val:+.10f} ({20*math.log10(abs(val)+1e-20):+7.2f} dB)")
