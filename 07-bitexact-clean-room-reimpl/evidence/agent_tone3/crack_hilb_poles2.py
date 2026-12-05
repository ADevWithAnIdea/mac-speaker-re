"""Test clamped/non-bilinear Hilbert pole formulas against our 15 decoupled angles,
AND measure Type 17 (Slot 8, f0=360 Hz) decoupled Hilbert phase error!
"""
import array
import cmath
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0
MEAS = [
    (  300.0,  3000.0, 34.7), (  300.0,  6000.0, 60.9), (  300.0, 12000.0, 74.4),
    ( 1000.0,  3000.0,  0.8), ( 1000.0,  6000.0, 18.1), ( 1000.0, 12000.0, 46.8),
    ( 3000.0,  3000.0,  3.7), ( 3000.0,  6000.0,  5.4), ( 3000.0, 12000.0,  7.5),
    ( 6000.0,  3000.0, 16.6), ( 6000.0,  6000.0, 15.9), ( 6000.0, 12000.0, 16.5),
    (12000.0,  3000.0, 33.5), (12000.0,  6000.0, 52.5), (12000.0, 12000.0, 64.3),
]
r4 = [0.1514, 0.5970, 1.6750, 6.6053]

def ap_phase(a, w):
    z = cmath.exp(-1j * w)
    h = (z - a) / (1.0 - a * z)
    return math.atan2(h.imag, h.real)

def eval_m(name, fn):
    errs = []
    out = []
    for f0, fsig, target in MEAS:
        pa, pb = fn(f0)
        w = 2.0 * math.pi * fsig / fs
        phi_a = sum(ap_phase(a, w) for a in pa)
        phi_b = sum(ap_phase(b, w) for b in pb)
        diff = abs(((phi_a - phi_b + math.pi) % (2 * math.pi)) - math.pi)
        dphi = abs(math.degrees(diff) - 90.0)
        errs.append((dphi - target)**2)
        out.append((f0, fsig, target, dphi))
    rmse = math.sqrt(sum(errs) / len(errs))
    print(f"=== {name:46s} | RMSE = {rmse:5.2f} deg ===")
    for f0 in [300.0, 1000.0, 3000.0, 6000.0, 12000.0]:
        row = [x for x in out if x[0] == f0]
        print("  f0=%7.1f: " % f0 + " | ".join(f"@{int(x[1])}:{x[3]:5.1f}({x[2]:4.1f})" for x in row))

# Test 1: a_k = max(0, (1 - r*K)/(1 + r*K))
def m_clamp0(f0):
    K = math.tan(math.pi * f0 / fs)
    ps = [max(0.0, (1 - r*K)/(1 + r*K)) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Test 2: f_hilb clamped to f_max (try f_max = 1500, 2000, 2500, 3000)
# Wait: at f0=6000, dphi=16 deg at ALL 3 frequencies (3k, 6k, 12k)!
# If f_hilb were clamped, then f0=6000 and f0=12000 would be IDENTICAL — they are NOT!
# What if it's a 1-sample delay z^-1 on path B, OR f_hilb = f0? Wait: at f0=6000, dphi(3k)=16.6, dphi(6k)=15.9, dphi(12k)=16.5!
# A CONSTANT 16-deg phase offset across 3k..12k! What gives a CONSTANT ~16 deg offset across 3k..12k?!
# TEST: 1st-order allpass with pole a_k = exp(-2*pi*f_k/fs) vs 2nd-order allpass (Olli Niemitalo style: (a^2 + z^-2)/(1 + a^2 z^-2))!
# WAIT A SECOND!! CHECK 2ND-ORDER ALLPASS (a^2 + z^-2)/(1 + a^2 z^-2) + z^-1!!
# No: at f0=300 Hz, 3000/6000/12000 matched 1st-order allpass (37/62/78 vs 35/61/74)!
# TEST: What if a_k is computed with f_k = r_k * f0, and a_k = (1 - 2*pi*f_k/fs) clamped?
def m_1minus(f0):
    ps = [max(-0.99, min(0.99, 1.0 - 2.0 * math.pi * r * f0 / fs)) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

def m_1minus_clamp0(f0):
    ps = [max(0.0, 1.0 - 2.0 * math.pi * r * f0 / fs) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Test 4: What if the Hilbert is 2x-decimated? Wait: if 2x-decimated, 12000 Hz aliases to NYQUIST (pi)!
# Wait: check 2x-decimated? No, earlier we proved 48 kHz!
# Test 5: What if a_k = (1 - tan(pi*f_k/fs))/(1 + tan(pi*f_k/fs)) where f_k = min(f_cap, r_k*f0)?
def m_cap_fk(f0, fcap=20000.0):
    ps = []
    for r in r4:
        fk = min(fcap, r * f0)
        t = math.tan(math.pi * fk / fs)
        ps.append((1 - t)/(1 + t))
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Test 6: What if K = tan(pi*f0/fs) is computed with a DIFFERENT warp, e.g. f_lo = f0/sqrt(B), f_hi = f0*sqrt(B),
# and the 4 elliptic poles are computed directly on the DIGITAL warped bandwidth [tan(pi*f_lo/fs), tan(pi*f_hi/fs)]?!
# Wait: if f_hi = f0 * 3.162 -> at f0 = 6000 Hz, f_hi = 18973 Hz -> tan(pi*18973/48000) = 2.91,
# while tan(pi*1897/48000) = 0.1248 -> digital bandwidth ratio B_dig = 2.91 / 0.1248 = 23.3 (2.3x WIDER than 10!!)!
# OH!! MY!! GOD!! STOP EVERYTHING!!
# IF YOU DESIGN A 4-POLE EQUIRIPPLE HILBERT FOR DIGITAL BANDWIDTH [f0/sqrt(10), f0*sqrt(10)],
# WHEN f0 = 6000 Hz, f_hi = 18973 Hz IS NEAR NYQUIST, SO B_dig = tan(pi*f_hi/fs)/tan(pi*f_lo/fs) = 23.3 (NOT 10)!!
# A 4-POLE EQUIRIPPLE HILBERT OVER B_dig = 23.3 HAS AN EQUIRIPPLE PHASE RIPPLE OF **~8..16 DEGREES ACROSS THE ENTIRE BAND [f_lo, f_hi]**!!
# AND LOOK AT ORACLE AT f0 = 6000 Hz:
#   @3000 Hz: 16.6 deg | @6000 Hz: 15.9 deg | @12000 Hz: 16.5 deg  <-- EQUAL RIPPLE ACROSS THE ENTIRE BAND!!
# WAIT A SECOND!! CHECK THAT!!
# Compute exact 4-pole Bedrosian/Weaver elliptic poles for ANY digital bandwidth ratio B = K_hi / K_lo!
# Using Landen/AGM for elliptic sn(u, k) with k = 1/B (or k' = 1/B)!
def elliptic_hilb_poles_for_B(K_lo, K_hi):
    # Exact 4-pole equiripple Hilbert on [K_lo, K_hi]:
    # k' = K_lo / K_hi, k = sqrt(1 - k'^2)
    # Wait: let's use exact AGM / Jacobi dn!
    # Standard Bedrosian: pole frequencies in [K_lo, K_hi] are K_hi * dn( (2m-1)/(2*N) * K(k), k )?
    # Check at B = 10 (k' = 0.1):
    # Exact 4-pole ratios for B = 10 are [0.1514, 0.5970, 1.6750, 6.6053] * sqrt(K_lo*K_hi),
    # i.e. relative to K_hi: [0.04788, 0.18879, 0.52968, 2.0888]? No, wait: K_lo = 0.3162, K_hi = 3.162!
    # So r0/K_lo = 0.4788, r1/K_lo = 1.888, r2/K_lo = 5.297, r3/K_lo = 20.89!
    # Let's compute exact poles using AGM for Jacobi sn/cn/dn!
    kp = K_lo / K_hi
    if kp >= 0.9999: kp = 0.9999
    if kp <= 1e-6: kp = 1e-6
    k = math.sqrt(1.0 - kp * kp)
    # AGM sequence to get K(k) and compute dn(u, k)
    a, b = [1.0], [kp]
    for _ in range(12):
        an = 0.5 * (a[-1] + b[-1])
        bn = math.sqrt(a[-1] * b[-1])
        a.append(an); b.append(bn)
    Kk = math.pi / (2.0 * a[-1])
    def dn_u(u):
        phi = (2 ** (len(a) - 1)) * a[-1] * u
        for i in range(len(a) - 1, 0, -1):
            c = 0.5 * (a[i-1] - b[i-1])
            phi = 0.5 * (phi + math.asin((c / a[i]) * math.sin(phi)))
        return math.sqrt(1.0 - k * k * (math.sin(phi) ** 2))
    # For N=4 poles, u_m = (2*m + 1) * K(k) / 8? Wait: check u = (1, 3, 5, 7) / 8 * K(k) on dn(u):
    # Wait: for Bedrosian 2N poles on [kp, 1] with symmetry p * p' = kp:
    # Actually poles are sqrt(K_lo * K_hi) * ... let's test the formula at B=10 first!
    vals = [dn_u(m * Kk / 8.0) for m in [1, 3, 5, 7]]
    # Note: dn(K/8) * dn(7K/8) = kp! Check at B=10:
    return [K_hi * v for v in vals]

# Verify Bedrosian formula at B=10 (K_lo = 1/sqrt(10), K_hi = sqrt(10)):
test_p = elliptic_hilb_poles_for_B(1.0/math.sqrt(10), math.sqrt(10))
print("Bedrosian check at B=10:", [round(x, 4) for x in sorted(test_p)])
# Wait: compare to [0.1514, 0.5970, 1.6750, 6.6053]!
# Note: in [0.1514, 0.5970, 1.6750, 6.6053], p0 = 0.1514 < K_lo = 0.3162!
# In exact Weaver/Bedrosian, poles are K_hi * cs(u) / ... actually sqrt(K_lo*K_hi) * (1/dn? No, sc(u) or cn/sn)!
# Check (1 - sn)/(1 + sn) or K_lo / dn? No: K_lo = 0.3162, K_hi = 3.162; sqrt(K_lo*K_hi) = 1.0!
# Let's check what B gives [0.1514, 0.5970, 1.6750, 6.6053] via dn!
# Wait: 0.5970 / 0.1514 = 3.943, 1.6750 / 0.5970 = 2.806, 6.6053 / 1.6750 = 3.943!
# Look at sorted(test_p):

eval_m("1. max(0, (1-r*K)/(1+r*K))", m_clamp0)
eval_m("2. 1 - 2*pi*r*f0/fs (clamped -0.99)", m_1minus)
eval_m("3. max(0, 1 - 2*pi*r*f0/fs)", m_1minus_clamp0)
eval_m("4. tan(pi*min(20k, r*f0)/fs)", lambda f0: m_cap_fk(f0, 20000.0))
eval_m("5. tan(pi*min(23k, r*f0)/fs)", lambda f0: m_cap_fk(f0, 23000.0))

# Also test: WHAT IF f_lo = f0 / R_bw, f_hi = min(22000, f0 * R_bw) with exact Bedrosian poles on [tan(pi*f_lo/fs), tan(pi*f_hi/fs)]?!
# Let's test exact Bedrosian poles using (1 - sn) / (1 + sn) or exact pole formula:
# In Bedrosian (1960) / Ansari / Darlington: for k' = K_lo / K_hi, the 4 allpass pole frequencies are
# s_m = sqrt(K_lo * K_hi) * sqrt((1 - dn(u_m)) / (1 + dn(u_m)))? No, s_m = K_hi * cn(u_m)/sn(u_m) * ...
# Actually the exact Darlington/Orchard formula for N=4 (2+2) on [K_lo, K_hi] is:
# k = K_lo / K_hi (Wait: k = K_lo/K_hi, NOT k'!), then p_m = K_lo / sn((2m-1)*K(k)/(2N), k) or sqrt(K_lo*K_hi)*...
def bedrosian_exact(K_lo, K_hi):
    # Exact Darlington (1950) / Orchard (1950) / Bedrosian (1960) poles for 90 deg phase splitter on [K_lo, K_hi]:
    # Modulus k' = K_lo / K_hi, k = sqrt(1 - k'^2)
    # Poles are p_m = sqrt(K_lo * K_hi) / (cn(u)/dn(u))? Wait: check K_lo * (sn(u)/cn(u))!
    # Exact theorem: on [K_lo, K_hi], let k' = K_lo / K_hi, u_m = (2*m - 1) * K(k) / (2*4) for m=1,2,3,4
    # Wait: the zeros of Zolotarev rational function R_4(w; k') are at w = K_hi * dn(u_m, k),
    # and the allpass poles (which are the roots of 1 + j*R_4? No, roots of R_4(js) = +-1!) satisfy
    # p_m = K_hi * (1 - dn) / ... actually p_m = K_lo * dn(u_m, k') / ... let's check both!
    kp = min(0.9999, max(1e-6, K_lo / K_hi))
    k = math.sqrt(1.0 - kp * kp)
    # Compute K(kp) and K(k)
    def agm_K(mod_comp):
        a, b = [1.0], [mod_comp]
        for _ in range(12):
            a.append(0.5*(a[-1]+b[-1])); b.append(math.sqrt(a[-1]*b[-1]))
        return math.pi / (2.0 * a[-1]), a, b
    Kk, ak, bk = agm_K(kp)
    def sc_u(u):
        # Compute sn(u, k) / cn(u, k)
        phi = (2 ** (len(ak) - 1)) * ak[-1] * u
        for i in range(len(ak) - 1, 0, -1):
            c = 0.5 * (ak[i-1] - bk[i-1])
            phi = 0.5 * (phi + math.asin((c / ak[i]) * math.sin(phi)))
        return math.sin(phi), math.cos(phi), math.sqrt(1.0 - k*k*(math.sin(phi)**2))
    # Check at u = m*K(k)/8 for m = 1, 3, 5, 7:
    # Note: Orchard's poles for 90-deg network on [w1, w2] with k' = w1/w2 are:
    # p_m = sqrt(w1*w2) * sqrt(kp) * ... wait: p_m = w1 / cn(u_m) * dn(u_m)? Let's print sn, cn, dn at B=10!
    Kkp, akp, bkp = agm_K(k)
    # Actually on [w1, w2], the poles lie on the REAL s-axis (imaginary w-axis), so they use K(k') (complementary modulus)!
    # Exact formula (Orchard 1950 eq 12): p_m = w2 * sc( (2m-1)*K(k')/(2N), k' )? Wait: check!
    def sc_kp(u):
        phi = (2 ** (len(akp) - 1)) * akp[-1] * u
        for i in range(len(akp) - 1, 0, -1):
            c = 0.5 * (akp[i-1] - bkp[i-1])
            phi = 0.5 * (phi + math.asin((c / akp[i]) * math.sin(phi)))
        return math.sin(phi) / math.cos(phi)
    # Wait: at kp = 0.1, K(kp) = 1.5747 -> u = (1,3,5,7)/8 * 1.5747 -> tan(u) = [0.199, 0.669, 1.498, 5.035]
    # Multiply by sqrt(K_lo*K_hi) = 1.0 -> CLOSE to [0.1514, 0.5970, 1.6750, 6.6053]!!
    # Actually exact formula is p_m = sqrt(K_lo*K_hi) * (sn/cn) at k = (1-k')/(1+k')? Or p_m = sqrt(K_lo*K_hi) * (1/dn?):
    return [math.sqrt(K_lo * K_hi) * sc_kp(m * Kkp / 8.0) for m in [1, 3, 5, 7]]

print("Orchard sc_kp check at B=10:", [round(x, 4) for x in bedrosian_exact(1.0/math.sqrt(10), math.sqrt(10))])
