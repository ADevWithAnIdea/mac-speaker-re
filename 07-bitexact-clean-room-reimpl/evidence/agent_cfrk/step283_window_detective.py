import math, struct

# Exact symmetric averages from step269 (with k=0 from sqrt(y0[0]/2))
# First get exact w[n] for n=0..24 (skipping n=8,16 where sinc=0)
# Using step269 values:
h_abs = {
    0: 0.37499817779,
    1: 0.29165206561,
    2: 0.1088663479,
    3: -0.0376774898,
    4: -0.0696451789,
    5: -0.0197672586,
    6: 0.0277283059,
    7: 0.0277848613,
    9: -0.0163532284,
    10: -0.0095125130,
    11: 0.0038696770,
    12: 0.0074951789,
    13: 0.0020905431,
    14: -0.0027605043,
    15: -0.0025194929,
    17: 0.0011314630,
    18: 0.0005514988,
    19: -0.0001821462,
    20: -0.0002757071,
    21: -0.0000571940,
    22: 0.0000523910,
    23: 0.00002973739,
    24: math.sqrt(struct.unpack("<f", struct.pack("<I", 0x000673d4))[0] / 2.0),
}

def sinc_fc(n, fc=0.375):
    if n == 0: return fc
    return math.sin(fc * math.pi * n) / (math.pi * n)

# Note: DC normalization! Wait: h[0] = 0.37499818, which is 0.375 / 1.00000486!
# What if the filter is normalized so sum(h) == 1.0?!
# Let's compute w_raw[n] = h[n] / sinc_fc(n) and normalize by w_raw[0]
w_obs = {n: (h_abs[n] / sinc_fc(n)) / (h_abs[0] / 0.375) for n in h_abs}
print(f"Scale factor h[0]/0.375 = {h_abs[0]/0.375:.10f} (1 - that = {1 - h_abs[0]/0.375:.3e})")
print(f"w_obs[24] = {w_obs[24]:.10f}, w_obs[23] = {w_obs[23]:.10f}, w_obs[12] = {w_obs[12]:.10f}")

def i0(x):
    s = 1.0; t = 1.0
    for k in range(1, 50):
        t *= (x * x) / (4.0 * k * k)
        s += t
        if t < 1e-16 * s: break
    return s

# Test 1: Kaiser with M = 48, 49, 50, 51, 52 (i.e. half-len R = 24, 24.5, 25, 25.5, 26)
print("\n=== Kaiser window: I0(beta*sqrt(1-(n/R)^2))/I0(beta) ===")
for R in [24.0, 24.5, 25.0, 25.5, 26.0, 24.0*(49/48), 25.25]:
    # Fit beta by golden section on max error over n=1..24
    lo, hi = 4.0, 16.0
    for _ in range(80):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        def err(b):
            ib = i0(b)
            return max(abs(w_obs[n] - i0(b * math.sqrt(max(0.0, 1.0 - (n/R)**2))) / ib) for n in w_obs if n > 0)
        if err(m1) < err(m2): hi = m2
        else: lo = m1
    b = 0.5 * (lo + hi)
    e = err(b)
    # Also check attenuation A_db -> beta = 0.1102*(A - 8.7)
    A = b / 0.1102 + 8.7
    print(f"  R={R:7.4f}: best beta={b:9.5f} (A={A:6.2f} dB) -> max_w_err={e:.3e}")

# Test 2: Standard named cosine-sum windows for M = 48, 49, 50 (R = 24, 24.5, 25)
print("\n=== Named cosine-sum windows ===")
named = {
    "Blackman (0.42,0.5,0.08)": [0.42, 0.50, 0.08],
    "Exact Blackman": [7938/18608, 9240/18608, 1430/18608],
    "Blackman-Harris 3t": [0.42323, 0.49755, 0.07922],
    "Blackman-Harris 4t": [0.35875, 0.48829, 0.14128, 0.01168],
    "Blackman-Nuttall": [0.3635819, 0.4891775, 0.1365995, 0.0106411],
    "Nuttall": [0.355768, 0.487396, 0.144232, 0.012604],
    "Nuttall cont 1st": [0.3635819, 0.4891775, 0.1365995, 0.0106411],
    "4t -92dB (Harris)": [0.35875, 0.48829, 0.14128, 0.01168],
    "4t -74dB (Harris)": [0.40217, 0.49703, 0.09892, 0.00188],
    "Hann^2": [0.375, 0.5, 0.125],
    "Hann^3": [0.3125, 0.46875, 0.1875, 0.03125],
    "Cos^3": [0.0],
}
for name, cs in named.items():
    if len(cs) < 2: continue
    for M in [48.0, 49.0, 50.0, 51.0, 52.0]:
        def wf(n):
            # centered at n=0 -> phi = pi + 2*pi*n/M -> cos(m*(pi + 2*pi*n/M)) = (-1)^m cos(2*pi*m*n/M)
            # standard window at k = M/2 + n has w(k) = sum_m (-1)^m c_m cos(2*pi*m*k/M) = sum_m c_m cos(2*pi*m*n/M)
            return sum(c * math.cos(2.0 * math.pi * m * n / M) for m, c in enumerate(cs))
        w0 = wf(0)
        e = max(abs(w_obs[n] - wf(n)/w0) for n in w_obs if n > 0)
        if e < 5e-3:
            print(f"  {name:25s} M={M:4.1f}: max_w_err={e:.3e}")

# Test 3: Fit arbitrary 3-term and 4-term cosine sum for M = 48, 49, 50, 51, 52!
print("\n=== Unconstrained 3-term & 4-term cosine-sum OLS ===")
ns = sorted([n for n in w_obs if n > 0])
for nterms in [3, 4]:
    for M in [48.0, 49.0, 50.0, 51.0, 52.0]:
        # Solve A c = b via normal equations (tiny 3x3 or 4x4)
        A = [[0.0]*nterms for _ in range(nterms)]
        b = [0.0]*nterms
        for n in [0] + ns:
            row = [math.cos(2.0 * math.pi * m * n / M) for m in range(nterms)]
            y = 1.0 if n == 0 else w_obs[n]
            for i in range(nterms):
                b[i] += row[i] * y
                for j in range(nterms):
                    A[i][j] += row[i] * row[j]
        # Gaussian elimination
        aug = [A[i] + [b[i]] for i in range(nterms)]
        for i in range(nterms):
            piv = aug[i][i]
            for j in range(i, nterms + 1): aug[i][j] /= piv
            for k in range(nterms):
                if k != i:
                    f = aug[k][i]
                    for j in range(i, nterms + 1): aug[k][j] -= f * aug[i][j]
        c = [aug[i][nterms] for i in range(nterms)]
        e = max(abs((1.0 if n==0 else w_obs[n]) - sum(c[m]*math.cos(2*math.pi*m*n/M) for m in range(nterms))) for n in [0]+ns)
        if e < 2e-3:
            cstr = ", ".join(f"{v:.7f}" for v in c)
            print(f"  {nterms}-term M={M:4.1f}: max_err={e:.3e} | c=[{cstr}]")

# Test 4: Check IF fc != 0.375?! Wait: y0[0] = 5.9256e-40 = 2*(w(24)*sin(9*pi)/(24*pi))^2 proved fc = 0.375 EXACTLY!
# Check cos^p(pi * n / M) for M = 48, 49, 50, 51, 52!
print("\n=== cos^p(pi*n/M) (power-of-cosine) ===")
for M in [48.0, 49.0, 50.0, 51.0, 52.0]:
    lo, hi = 1.0, 8.0
    for _ in range(60):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        def err(p):
            return max(abs(w_obs[n] - (max(0.0, math.cos(math.pi * n / M))**p)) for n in ns)
        if err(m1) < err(m2): hi = m2
        else: lo = m1
    p = 0.5*(lo+hi)
    print(f"  M={M:4.1f}: best p={p:.5f} -> max_err={err(p):.3e}")
