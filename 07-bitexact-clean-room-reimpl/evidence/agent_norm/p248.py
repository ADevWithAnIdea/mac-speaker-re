import array, ctypes, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

# 1. Exact analytical fit to p247's ultra-clean (cdf, tau) curve (dk=15..31)!
data = [
    (0.5205, 4.9185),
    (0.5445, 4.8698),
    (0.5665, 4.7816),
    (0.5869, 4.6708),
    (0.6057, 4.5164),
    (0.6232, 4.3908),
    (0.6395, 4.1958),
    (0.6548, 4.0155),
    (0.6691, 3.8510),
    (0.6826, 3.6166),
    (0.6953, 3.4285),
    (0.7073, 3.2074),
    (0.7186, 2.9741),
    (0.7294, 2.7472),
    (0.7398, 2.5068),
    (0.7496, 2.2511),
    (0.7591, 2.0033),
]

print("=== 1. EXACT SHAPE ANALYSIS OF p247 tau(cdf) ===")
print("  cdf    |  tau_ex |  R=c/(1-c) | 2c-1   | 5-tau  | (5-tau)/(2c-1)^2 | (5-tau)/(c-0.5)^2 | (5-tau)/(R-1)")
for c, t in data:
    R = c / (1.0 - c)
    u = 2*c - 1
    d = 5.0 - t
    print(f" {c:.4f} | {t:7.4f} |   {R:7.4f}  | {u:.4f} | {d:6.4f} |      {d/(u*u):8.4f}    |     {d/((c-0.5)**2):8.4f}      |   {d/(R-1):7.4f}")

# Fit general models:
# A: tau = 5 - A * (c - c0)^p
# B: tau = 5 - A * (R - R0)^p
# C: tau = a + b*c + d*c^2 (quadratic in cdf)
# D: tau = a + b*R + d*R^2
# E: tau = 5 - 3 * ((R - R0)/(R1 - R0))^p
# F: tau = 5 / (1 + a*(c-c0)^p)
# G: 1/tau = 0.2 + A*(c-c0)^p
# H: dec = dec5 - A*(c-c0)^p
print("\n=== 2. BEST FITS TO p247 (cdf, tau) ===")
def rms(preds):
    return math.sqrt(sum((p-t)**2 for p, (_, t) in zip(preds, data))/len(data))

# Quad in cdf: tau = 5 - 3 * ((c - c0)/(c1 - c0))^p
best_c = (1e9,)
for ic0 in range(450, 560, 2):
    c0 = ic0 / 1000.0
    for ic1 in range(750, 770, 1):
        c1 = ic1 / 1000.0
        for ip in range(100, 300, 5):
            p = ip / 100.0
            preds = [5.0 if c <= c0 else (2.0 if c >= c1 else 5.0 - 3.0*((c-c0)/(c1-c0))**p) for c, _ in data]
            e = rms(preds)
            if e < best_c[0]: best_c = (e, c0, c1, p)
print(f"  cdf pow:  rms={best_c[0]:.5f} s | c0={best_c[1]:.3f}, c1={best_c[2]:.3f}, p={best_c[3]:.2f}")

# Check exact c0=0.50, c1=0.76, p=2.0 and p=1.8..2.2
for c0, c1, p in [(0.50, 0.76, 2.0), (0.50, 0.75, 2.0), (0.50, 0.76, 1.8), (0.50, 0.76, 1.9), (0.48, 0.76, 2.0), (0.51, 0.76, 2.0)]:
    preds = [5.0 if c <= c0 else (2.0 if c >= c1 else 5.0 - 3.0*((c-c0)/(c1-c0))**p) for c, _ in data]
    print(f"    cdf_pow({c0:.2f},{c1:.2f},p={p:.1f}): rms={rms(preds):.5f} s")

# R pow: tau = 5 - 3 * ((R - R0)/(R1 - R0))^p
best_r = (1e9,)
for ir0 in range(95, 135, 1):
    r0 = ir0 / 100.0
    for ir1 in range(305, 330, 1):
        r1 = ir1 / 100.0
        for ip in range(80, 200, 5):
            p = ip / 100.0
            preds = []
            for c, _ in data:
                R = c/(1.0-c)
                preds.append(5.0 if R <= r0 else (2.0 if R >= r1 else 5.0 - 3.0*((R-r0)/(r1-r0))**p))
            e = rms(preds)
            if e < best_r[0]: best_r = (e, r0, r1, p)
print(f"  R pow:    rms={best_r[0]:.5f} s | R0={best_r[1]:.2f}, R1={best_r[2]:.2f}, p={best_r[3]:.2f}")

# Check R linear specifically
best_rl = (1e9,)
for ir0 in range(100, 140, 1):
    r0 = ir0 / 100.0
    for ir1 in range(305, 330, 1):
        r1 = ir1 / 100.0
        preds = [5.0 if c/(1-c) <= r0 else (2.0 if c/(1-c) >= r1 else 5.0 - 3.0*(c/(1-c)-r0)/(r1-r0)) for c, _ in data]
        e = rms(preds)
        if e < best_rl[0]: best_rl = (e, r0, r1)
print(f"  R lin:    rms={best_rl[0]:.5f} s | R0={best_rl[1]:.2f}, R1={best_rl[2]:.2f}")

# Check 1-step SHIFTED cdf! i.e. tau(dk) = f(cdf(dk-1))!
print("\n=== 3. TEST 1-STEP DELAYED cdf(dk-1) -> tau(dk) ===")
data_d1 = [(data[i-1][0], data[i][1]) for i in range(1, len(data))]
def rms1(preds):
    return math.sqrt(sum((p-t)**2 for p, (_, t) in zip(preds, data_d1))/len(data_d1))
best_c1 = (1e9,)
for ic0 in range(450, 560, 2):
    c0 = ic0 / 1000.0
    for ic1 in range(740, 765, 1):
        c1 = ic1 / 1000.0
        for ip in range(100, 300, 5):
            p = ip / 100.0
            preds = [5.0 if c <= c0 else (2.0 if c >= c1 else 5.0 - 3.0*((c-c0)/(c1-c0))**p) for c, _ in data_d1]
            e = rms1(preds)
            if e < best_c1[0]: best_c1 = (e, c0, c1, p)
print(f"  d1 cdf pow: rms={best_c1[0]:.5f} s | c0={best_c1[1]:.3f}, c1={best_c1[2]:.3f}, p={best_c1[3]:.2f}")

best_r1 = (1e9,)
for ir0 in range(95, 135, 1):
    r0 = ir0 / 100.0
    for ir1 in range(290, 325, 1):
        r1 = ir1 / 100.0
        for ip in range(80, 200, 5):
            p = ip / 100.0
            preds = [5.0 if c/(1-c) <= r0 else (2.0 if c/(1-c) >= r1 else 5.0 - 3.0*((c/(1-c)-r0)/(r1-r0))**p) for c, _ in data_d1]
            e = rms1(preds)
            if e < best_r1[0]: best_r1 = (e, r0, r1, p)
print(f"  d1 R pow:   rms={best_r1[0]:.5f} s | R0={best_r1[1]:.2f}, R1={best_r1[2]:.2f}, p={best_r1[3]:.2f}")

# Check exact d1 cdf_pow(0.50, 0.75, 2.0) and R_lin(1.0, 3.0)!!
for lbl, fn in [
    ("d1 cdf_quad(0.50, 0.75)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*((c-0.5)/0.25)**2)),
    ("d1 R_lin(1.0, 3.0)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*(c/(1-c)-1.0)/2.0)),
    ("d1 R_pow(1.0, 3.0, 1.5)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*((c/(1-c)-1.0)/2.0)**1.5)),
    ("d1 R_pow(1.0, 3.0, 1.2)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*((c/(1-c)-1.0)/2.0)**1.2)),
    ("d0 cdf_quad(0.50, 0.75)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*((c-0.5)/0.25)**2)),
    ("d0 R_lin(1.0, 3.0)", lambda c: 5.0 if c<=0.5 else (2.0 if c>=0.75 else 5.0 - 3.0*(c/(1-c)-1.0)/2.0)),
]:
    if lbl.startswith("d1"):
        e = rms1([fn(c) for c, _ in data_d1])
    else:
        e = rms([fn(c) for c, _ in data])
    print(f"    {lbl:28s}: rms={e:.5f} s")
