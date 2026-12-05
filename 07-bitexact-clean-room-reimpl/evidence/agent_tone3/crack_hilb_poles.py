"""Test Hilbert allpass pole discretization formulas against our 15 exact decoupled measurements,
AND probe Type 17 (Slot 8, f0=360 Hz) Hilbert phase error directly!
"""
import array
import cmath
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

# Exact measured decoupled dphi(f0, f_sig) in degrees:
MEAS = [
    (  300.0,  3000.0, 34.7), (  300.0,  6000.0, 60.9), (  300.0, 12000.0, 74.4),
    ( 1000.0,  3000.0,  0.8), ( 1000.0,  6000.0, 18.1), ( 1000.0, 12000.0, 46.8),
    ( 3000.0,  3000.0,  3.7), ( 3000.0,  6000.0,  5.4), ( 3000.0, 12000.0,  7.5),
    ( 6000.0,  3000.0, 16.6), ( 6000.0,  6000.0, 15.9), ( 6000.0, 12000.0, 16.5),
    (12000.0,  3000.0, 33.5), (12000.0,  6000.0, 52.5), (12000.0, 12000.0, 64.3),
]

def ap_phase(a, w):
    # H(z) = (z^-1 - a) / (1 - a*z^-1) -> pole at z = +a!
    z = cmath.exp(-1j * w)
    h = (z - a) / (1.0 - a * z)
    return math.atan2(h.imag, h.real)

def eval_model(name, make_poles):
    errs = []
    out = []
    for f0, fsig, target in MEAS:
        pa, pb = make_poles(f0)
        w = 2.0 * math.pi * fsig / fs
        phi_a = sum(ap_phase(a, w) for a in pa)
        phi_b = sum(ap_phase(b, w) for b in pb)
        diff = abs(((phi_a - phi_b + math.pi) % (2 * math.pi)) - math.pi)
        dphi = abs(math.degrees(diff) - 90.0)
        errs.append((dphi - target) ** 2)
        out.append((f0, fsig, target, dphi))
    rmse = math.sqrt(sum(errs) / len(errs))
    print(f"=== {name:42s} | RMSE = {rmse:5.2f} deg ===")
    for f0 in [300.0, 1000.0, 3000.0, 6000.0, 12000.0]:
        row = [x for x in out if x[0] == f0]
        s = " | ".join(f"@{int(x[1])}: pred={x[3]:5.1f} (ora={x[2]:4.1f})" for x in row)
        print(f"  f0={f0:7.1f}: {s}")

r4 = [0.1514, 0.5970, 1.6750, 6.6053]

# Model 1: Current bilinear K = tan(pi*f0/fs), t_k = r_k * K
def m_bilin_K(f0):
    K = math.tan(math.pi * f0 / fs)
    ps = [(1 - r*K)/(1 + r*K) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 2: Unwarped linear w = pi*f0/fs, t_k = r_k * w (NO tan!)
def m_lin_w(f0):
    K = math.pi * f0 / fs
    ps = [(1 - r*K)/(1 + r*K) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 3: Matched-Z a_k = exp(-2*pi*r_k*f0/fs)
def m_exp(f0):
    ps = [math.exp(-2.0 * math.pi * r * f0 / fs) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 4: Individual pole bilinear t_k = tan(min(0.49*pi, pi*r_k*f0/fs))
def m_ind_tan(f0):
    ps = []
    for r in r4:
        x = min(0.495 * math.pi, math.pi * r * f0 / fs)
        t = math.tan(x)
        ps.append((1 - t)/(1 + t))
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 5: Matched-Z with 1st-order s -> z: a_k = (1 - 2*pi*r_k*f0/fs) clamped? No, try 2*pi*r*f0/fs in (1-t)/(1+t)!
def m_lin_2pi(f0):
    K = 2.0 * math.pi * f0 / fs
    ps = [(1 - r*K)/(1 + r*K) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 6: Unwrapped tan(pi*r*f0/fs) WITHOUT clamp!
def m_ind_tan_raw(f0):
    ps = []
    for r in r4:
        t = math.tan(math.pi * r * f0 / fs)
        ps.append((1 - t)/(1 + t))
    return [ps[0], ps[2]], [ps[1], ps[3]]

# Model 7: 2nd-order allpass Hilbert? Wait: what about 2x-decimated?
def m_2x_bilin(f0):
    # At fs/2 = 24000 Hz, w_dec = 2*w!
    K = math.tan(math.pi * min(f0, 11900.0) / (fs * 0.5))
    ps = [(1 - r*K)/(1 + r*K) for r in r4]
    return [ps[0], ps[2]], [ps[1], ps[3]]

eval_model("1. r_k * tan(pi*f0/fs) [current]", m_bilin_K)
eval_model("2. r_k * (pi*f0/fs) [no tan]", m_lin_w)
eval_model("3. exp(-2*pi*r_k*f0/fs) [matched-Z]", m_exp)
eval_model("4. tan(min(0.495pi, pi*r_k*f0/fs))", m_ind_tan)
eval_model("5. r_k * (2*pi*f0/fs)", m_lin_2pi)
eval_model("6. tan(pi*r_k*f0/fs) [raw]", m_ind_tan_raw)

# Also check Model 3 with 1-sample delay or f_hilb scaling!
# Check Model 3 at various alpha: a_k = exp(-alpha * 2*pi*r_k*f0/fs)
best = (999.0, 0.0)
for ia in range(50, 200):
    alpha = ia * 0.01
    errs = []
    for f0, fsig, target in MEAS:
        ps = [math.exp(-alpha * 2.0 * math.pi * r * f0 / fs) for r in r4]
        w = 2.0 * math.pi * fsig / fs
        phi_a = ap_phase(ps[0], w) + ap_phase(ps[2], w)
        phi_b = ap_phase(ps[1], w) + ap_phase(ps[3], w)
        diff = abs(((phi_a - phi_b + math.pi) % (2 * math.pi)) - math.pi)
        dphi = abs(math.degrees(diff) - 90.0)
        errs.append((dphi - target) ** 2)
    rmse = math.sqrt(sum(errs) / len(errs))
    if rmse < best[0]:
        best = (rmse, alpha)
print(f"\nBest matched-Z alpha = {best[1]:.2f} -> RMSE = {best[0]:.2f} deg")
