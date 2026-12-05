"""Step 26: (1) Crack exact OS=1 window via os_mode=2, (2) Crack exact DeEsser biquad via exact matched-Z/Vicanek/Orfanidis + flavor=0 residual,
(3) Crack Limiter release, MinFastGain, TruePeak=1, and Block 0/1 +1 ULP."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

print("=== 1. EXTRACT EXACT WINDOW w[0..24] FROM os_mode=2 (fc=17/48, NONZERO AT n=24!) ===")
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_os2 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 2), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid2 = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_os2)
h_id2 = [oid2[i*2] for i in range(100, 149)]
M_fft = 4096
G2 = []
for b in range(M_fft):
    w2x = 2.0 * math.pi * b / M_fft
    if w2x > math.pi: w2x = 2.0 * math.pi - w2x
    if w2x <= math.pi / 2.0:
        w1x = 2.0 * w2x
        Hw = h_id2[24] + 2.0 * sum(h_id2[24 + m] * math.cos(m * w1x) for m in range(1, 25))
        G2.append(math.sqrt(max(0.0, Hw)))
    else:
        G2.append(0.0)
g2 = [sum(G2[b] * math.cos(2.0 * math.pi * b * n / M_fft) for b in range(M_fft)) / M_fft for n in range(-24, 25)]
fc2 = 17.0 / 48.0
print(f"  os_mode=2 g2[24]={g2[24]:.10f} vs 17/48={fc2:.10f}")
w2 = []
for n in range(25):
    sv = 1.0 if n == 0 else math.sin(math.pi * fc2 * n) / (math.pi * fc2 * n)
    w2.append(g2[24 + n] / (fc2 * sv))
# Normalize w2 so w2[0] = 1
w2n = [v / w2[0] for v in w2]
print("  w2n[n] for n=0..24:")
for n in [0, 1, 2, 4, 8, 12, 16, 20, 22, 23, 24]:
    print(f"    n={n:2d}: w={w2n[n]:.8f}")

# Test Kaiser with M = 25, 25.5, 26, 27, 28, AND test cosine-sum (4-term/5-term), AND test Dolph-Chebyshev / Hann^p!
def bessel_i0(x):
    s = 1.0; t = 1.0
    for k in range(1, 40):
        t *= (0.5 * x / k) ** 2; s += t
    return s

for M_rad in [24.0, 25.0, 25.5, 26.0, 27.0, 28.0, 30.0]:
    best = (1e9, 0.0)
    for b100 in range(950, 2000, 10):
        beta = b100 / 100.0
        i0b = bessel_i0(beta)
        err = max(abs(bessel_i0(beta * math.sqrt(max(0.0, 1.0 - (n/M_rad)**2)))/i0b - w2n[n]) for n in range(25))
        if err < best[0]:
            best = (err, beta)
    print(f"  Kaiser M={M_rad:4.1f}: best beta={best[1]:.2f}, max_w_err={best[0]:.3e}")

# Test cos^p(pi * n / (2 * M)) (power-of-cosine / Hann^p)!
for M_rad in [24.0, 24.5, 25.0, 25.5, 26.0]:
    best = (1e9, 0.0)
    for p10 in range(10, 100):
        p = p10 / 10.0
        err = max(abs((math.cos(math.pi * n / (2.0 * M_rad))**p) - w2n[n]) for n in range(25))
        if err < best[0]:
            best = (err, p)
    print(f"  cos^p M={M_rad:4.1f}: best p={best[1]:.1f}, max_w_err={best[0]:.3e}")

print("\n=== 2. TEST DE-ESSER CANDIDATES (Matched-Z, Vicanek, Orfanidis, 2-stage) ===")
meas_10k = [(500, -0.160), (1000, -0.622), (2000, -2.131), (4000, -5.794), (6000, -9.043),
            (8000, -11.253), (10000, -11.955), (14000, -10.390), (16000, -9.344),
            (18000, -8.481), (20000, -7.840), (22000, -7.455), (23500, -7.331)]

def eval_bq(b, a, f, fs=48000.0):
    z = cmath.exp(-1j * 2 * math.pi * f / fs)
    H = (b[0] + b[1]*z + b[2]*z*z) / (a[0] + a[1]*z + a[2]*z*z)
    return 20.0 * math.log10(abs(H))

# Candidate 1: Matched-Z of H(s) = (s^2 + (w0/Q)*s + w0^2) / (s^2 + (V*w0/Q)*s + w0^2)
w0 = 2.0 * math.pi * 10000.0 / 48000.0
Q = 1.0; V = 10.0 ** (12.0 / 20.0)
# Roots of s^2 + 2*zeta*w0*s + w0^2: s = w0 * (-zeta +/- sqrt(zeta^2 - 1))
def poly_from_matched_z(zeta, w0):
    disc = zeta*zeta - 1.0
    if disc >= 0:
        r1 = math.exp(w0 * (-zeta + math.sqrt(disc)))
        r2 = math.exp(w0 * (-zeta - math.sqrt(disc)))
        return [1.0, -(r1 + r2), r1 * r2]
    else:
        re = math.exp(-w0 * zeta)
        im = w0 * math.sqrt(-disc)
        return [1.0, -2.0 * re * math.cos(im), re * re]
b_mz = poly_from_matched_z(0.5 / Q, w0)
a_mz = poly_from_matched_z(0.5 * V / Q, w0)
# Normalize DC gain to 1.0
g_dc = sum(a_mz) / sum(b_mz)
b_mz = [x * g_dc for x in b_mz]
err_mz = max(abs(eval_bq(b_mz, a_mz, f) - m) for f, m in meas_10k)
print(f"  Matched-Z (V=10^(G/20), Q=1): max_err = {err_mz:.4f} dB, H(23.5k)={eval_bq(b_mz, a_mz, 23500):.3f} dB, H(10k)={eval_bq(b_mz, a_mz, 10000):.3f} dB")

# Candidate 2: Vicanek (2016) Matched Peaking EQ!
# Also test Vicanek / Matched-Z with Q_eff = Q/sqrt(2) or Q*sqrt(2) or A=10^(G/40)
for name, z_num, z_den in [
    ("MZ z_n=1/(2Q), z_d=V/(2Q)", 0.5/Q, 0.5*V/Q),
    ("MZ z_n=1/(2Q*sqrt(V)), z_d=sqrt(V)/(2Q)", 0.5/(Q*math.sqrt(V)), 0.5*math.sqrt(V)/Q),
    ("MZ z_n=1/(Q), z_d=V/(Q)", 1.0/Q, V/Q),
]:
    bm = poly_from_matched_z(z_num, w0)
    am = poly_from_matched_z(z_den, w0)
    g = sum(am) / sum(bm)
    bm = [x * g for x in bm]
    err = max(abs(eval_bq(bm, am, f) - m) for f, m in meas_10k)
    print(f"  {name:42s}: max_err={err:.4f} dB  H(10k)={eval_bq(bm, am, 10000):.3f}  H(23.5k)={eval_bq(bm, am, 23500):.3f}")

# Candidate 3: Direct 5-param nonlinear fit to meas_10k to see exact b, a of H_pre!
# Wait: compare Matched-Z (first one) at EVERY frequency of meas_10k!
print("  Detailed Matched-Z (z_n=1/(2Q), z_d=V/(2Q)) vs meas_10k:")
for f, m in meas_10k:
    p = eval_bq(b_mz, a_mz, f)
    print(f"    f={f:5d} Hz: meas={m:+7.3f}  MZ={p:+7.3f}  diff={m-p:+6.3f}")

# Also test Matched-Z on flavor=0, de=12, os=0 residual tail!!
# Wait: H_post = exact inverse of H_pre (swap b and a!) -> test whether 3-tier biquad of b_mz/a_mz -> a_mz/b_mz matches flavor=0, de=12!

print("\n=== 3. LIMITER FULL BALLISTICS PROBE (TruePeak=0 vs TruePeak=1, release, MinFastGain) ===")
# Feed L=2.0 impulse at t=100, R=0.01 probe, length=2048 so we see FULL release back to 1.0!
N_lim = 2048
sig_ped = array.array("f", [0.0] * (N_lim * 2))
for i in range(N_lim):
    sig_ped[i*2] = 2.0 if i == 100 else 0.0
    sig_ped[i*2+1] = 0.01

for tp in [0, 1]:
    for mfg, fgrt in [(20.0, 1.0), (0.0, 1.0), (20.0, 10.0), (3.0, 1.0)]:
        ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0),
              ("ControlFreakLF", 6, tp), ("ControlFreakLF", 4, mfg), ("ControlFreakLF", 5, fgrt)]
        o = oracle.run_box("ControlFreakLF", sig_ped, in_ch=2, block_size=512, overrides=ov)
        g = [o[i*2+1] / 0.01 for i in range(N_lim)]
        # Find where g reaches min, where g starts rising, and sample points along release!
        g_min = min(g[100:200])
        i_min = min(range(100, 200), key=lambda i: g[i])
        i_rise = next((i for i in range(i_min, N_lim) if g[i] > g_min + 1e-5), None)
        i_done = next((i for i in range(i_min, N_lim) if g[i] > 0.9999), None)
        print(f"  TP={tp} MinFast={mfg:4.1f} FastRel={fgrt:4.1f}ms: g_min={g_min:.6f} ({20*math.log10(g_min):+6.2f}dB) @t={i_min}, rise@t={i_rise}, 99.99%@t={i_done}")
        if tp == 0 and mfg == 20.0 and fgrt == 1.0:
            print("    Release curve (TP=0, MinFast=20, FastRel=1ms):")
            for t in [123, 124, 150, 170, 171, 172, 175, 180, 190, 200, 220, 250, 300, 400, 600, 1000]:
                print(f"      t={t:4d} (lag={t-100:+4d}): g={g[t]:.8f} ({20*math.log10(g[t]):+8.4f} dB)")
