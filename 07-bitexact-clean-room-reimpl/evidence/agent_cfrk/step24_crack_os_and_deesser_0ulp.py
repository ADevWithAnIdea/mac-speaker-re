"""Step 24: Crack (1) exact OS=1 49-tap 2x FIR window to 0 ULP, (2) exact DeEsser biquad to 0 ULP,
(3) exact Saturator 2-multiply linear gain & 0.002 dB smoother."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("=== 1. IDENTIFY EXACT 49-TAP 2x OVERSAMPLING FIR g[0..48] ===")
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_id)
h_id = [oid[i*2] for i in range(100, 149)]

# Reconstruct g[0..48] with high-res FFT (4096)
M_fft = 4096
G_spec = []
for b in range(M_fft):
    w2x = 2.0 * math.pi * b / M_fft
    if w2x > math.pi: w2x = 2.0 * math.pi - w2x
    if w2x <= math.pi / 2.0:
        w1x = 2.0 * w2x
        Hw = h_id[24] + 2.0 * sum(h_id[24 + m] * math.cos(m * w1x) for m in range(1, 25))
        G_spec.append(math.sqrt(max(0.0, Hw)))
    else:
        G_spec.append(0.0)
g = [sum(G_spec[b] * math.cos(2.0 * math.pi * b * n / M_fft) for b in range(M_fft)) / M_fft for n in range(-24, 25)]

# Divide g[24+n] by 0.375 * sinc(0.375 * n) to expose the exact window w[n]!
print("  Window w[n] = g[24+n] / (0.375 * sinc(0.375*n)) for n=0..23 (skipping zeros n=8,16):")
def bessel_i0(x):
    s = 1.0; t = 1.0
    for k in range(1, 30):
        t *= (0.5 * x / k) ** 2
        s += t
    return s

win_obs = {}
for n in range(0, 24):
    if n in (8, 16): continue
    sinc_val = 1.0 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * 0.375 * n)
    wn = g[24 + n] / (0.375 * sinc_val)
    win_obs[n] = wn

# Fit Kaiser beta (with radius M=24 vs 24.5 vs 25) and Blackman / Blackman-Harris / Nuttall!
for M_rad in [24.0, 24.5, 25.0]:
    best = (1e9, 0.0)
    for b100 in range(400, 1200, 5):
        beta = b100 / 100.0
        i0b = bessel_i0(beta)
        # Allow tiny scale factor (sum normalization)
        scale = win_obs[0]
        err = max(abs(scale * bessel_i0(beta * math.sqrt(max(0.0, 1.0 - (n/M_rad)**2))) / i0b - w) for n, w in win_obs.items())
        if err < best[0]:
            best = (err, beta)
    print(f"  Kaiser M={M_rad}: best beta={best[1]:.3f}, max_win_err={best[0]:.3e}")

# Refine beta around best!
M_rad = 24.0
best = (1e9, 0.0)
for b10000 in range(70000, 100000, 10):
    beta = b10000 / 10000.0
    i0b = bessel_i0(beta)
    scale = win_obs[0]
    err = max(abs(scale * bessel_i0(beta * math.sqrt(max(0.0, 1.0 - (n/M_rad)**2))) / i0b - w) for n, w in win_obs.items())
    if err < best[0]:
        best = (err, beta)
print(f"  Kaiser M=24 refined: beta={best[1]:.5f}, max_win_err={best[0]:.3e}")

# Also test Blackman / Blackman-Harris / Kaiser-Bessel with exact n=0..24!
# Compare g[24+n] directly against Kaiser(beta) * sinc(0.375*n) normalized to sum=1
beta_opt = best[1]
def make_kaiser_sinc(fc_norm, beta, L=49, M_rad=24.0):
    mid = (L - 1) // 2
    i0b = bessel_i0(beta)
    taps = []
    for i in range(L):
        n = i - mid
        sinc_v = 1.0 if n == 0 else math.sin(math.pi * fc_norm * n) / (math.pi * fc_norm * n)
        r = n / M_rad
        w = bessel_i0(beta * math.sqrt(max(0.0, 1.0 - r*r))) / i0b if abs(r) <= 1.0 else 0.0
        taps.append(fc_norm * sinc_v * w)
    s = sum(taps)
    return [t / s for t in taps]

# Check standard windows: Blackman (0.42, 0.5, 0.08), Exact Blackman, Blackman-Harris 4-term, Nuttall, Hamming, Hann, Kaiser(beta=6,7,8,8.5,9,10)
def test_win(name, w_fn):
    taps = []
    for i in range(49):
        n = i - 24
        sinc_v = 1.0 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * 0.375 * n)
        taps.append(0.375 * sinc_v * w_fn(i, 49))
    s = sum(taps)
    taps = [t / s for t in taps]
    # Compute 2*(taps*taps)[2k] vs h_id[k]
    h_pred = []
    for k in range(49):
        m = 2 * k
        acc = sum(taps[j] * taps[m - j] for j in range(49) if 0 <= m - j < 49)
        h_pred.append(2.0 * acc)
    err = max(abs(h_pred[k] - h_id[k]) for k in range(49))
    print(f"  Window {name:28s}: max |h_pred - h_id| = {err:.3e}")

test_win("Kaiser(beta_opt, M=24)", lambda i, L: bessel_i0(beta_opt * math.sqrt(max(0.0, 1.0 - ((i-24)/24.0)**2))) / bessel_i0(beta_opt))
for beta in [7.0, 7.5, 8.0, 8.5, 8.6, 8.65, 8.7, 9.0, 9.5, 10.0]:
    test_win(f"Kaiser(beta={beta:.2f}, M=24)", lambda i, L, b=beta: bessel_i0(b * math.sqrt(max(0.0, 1.0 - ((i-24)/24.0)**2))) / bessel_i0(b))
test_win("Blackman (N=48)", lambda i, L: 0.42 - 0.5*math.cos(2*math.pi*i/48) + 0.08*math.cos(4*math.pi*i/48))
test_win("Blackman-Harris 4-term (N=48)", lambda i, L: 0.35875 - 0.48829*math.cos(2*math.pi*i/48) + 0.14128*math.cos(4*math.pi*i/48) - 0.01168*math.cos(6*math.pi*i/48))
test_win("Blackman-Nuttall (N=48)", lambda i, L: 0.3635819 - 0.4891775*math.cos(2*math.pi*i/48) + 0.1365995*math.cos(4*math.pi*i/48) - 0.0106411*math.cos(6*math.pi*i/48))
test_win("Hann^2 (N=48)", lambda i, L: (0.5*(1 - math.cos(2*math.pi*i/48)))**2)
test_win("Blackman (N=50, i+1)", lambda i, L: 0.42 - 0.5*math.cos(2*math.pi*(i+1)/50) + 0.08*math.cos(4*math.pi*(i+1)/50))
test_win("Blackman-Harris (N=50, i+1)", lambda i, L: 0.35875 - 0.48829*math.cos(2*math.pi*(i+1)/50) + 0.14128*math.cos(4*math.pi*(i+1)/50) - 0.01168*math.cos(6*math.pi*(i+1)/50))

print("\n=== 2. IDENTIFY EXACT DE-ESSER BIQUAD FORMULA ===")
# Measured |H_pre(f)| from Step 22 (f0=10000, Q=1, strength=12 dB -> -12 dB cut!)
meas_de = [(500, -0.160), (1000, -0.622), (2000, -2.131), (4000, -5.794), (6000, -9.043),
           (8000, -11.253), (10000, -11.955), (14000, -10.390), (16000, -9.344), (20000, -7.840)]
# Test different peaking EQ formulas!
# 1) RBJ peaking with different Q mappings (e.g. Q_eff = Q/A, Q/A^2, Q*sqrt(2), etc.)
# 2) Zoelzer / DAFX / bilinear peaking with V0 = 10^(G/20), K = tan(pi*f0/fs)
# 3) Orfanidis / matched-Z / analog peaking at 2x fs (96 kHz!)
def eval_bq_db(b0, b1, b2, a1, a2, f, fs=48000.0):
    z = cmath.exp(-1j * 2 * math.pi * f / fs)
    H = (b0 + b1*z + b2*z*z) / (1.0 + a1*z + a2*z*z)
    return 20.0 * math.log10(abs(H))

# Test RBJ peaking at 48kHz across Q_eff AND at 96kHz across Q_eff!
for fs_try in [48000.0, 96000.0]:
    best = (1e9, None)
    for q_idx in range(10, 200):
        Q = q_idx / 100.0
        A = 10.0 ** (-12.0 / 40.0)
        w0 = 2.0 * math.pi * 10000.0 / fs_try
        alpha = math.sin(w0) / (2.0 * Q)
        a0 = 1.0 + alpha / A
        b0, b1, b2 = (1 + alpha*A)/a0, -2*math.cos(w0)/a0, (1 - alpha*A)/a0
        a1, a2 = -2*math.cos(w0)/a0, (1 - alpha/A)/a0
        err = max(abs(eval_bq_db(b0, b1, b2, a1, a2, f, fs_try) - m) for f, m in meas_de)
        if err < best[0]:
            best = (err, Q)
    print(f"  RBJ peaking at fs={fs_try:.0f}: best Q={best[1]:.3f}, max_err={best[0]:.4f} dB")

# Test bilinear peaking where K = tan(pi*f0/fs) and H(s) = (s^2 + s*(w0/Q)*G_num + w0^2) / (s^2 + s*(w0/Q)*G_den + w0^2)
# Check BOTH peaking AND high-shelf!
# Wait: look at 20000 Hz = -7.84 dB vs 10000 Hz = -11.96 dB -> definitely peaking, NOT high-shelf!
# Wait: what about Q = 0.25 (which is 1 / 10^(12/20) = 0.2512)!!
# CHECK: for G = -12 dB, V = 10^(-12/20) = 0.2511886!
# If H(s) = (s^2 + V*(w0/Q)*s + w0^2) / (s^2 + (w0/Q)*s + w0^2) (constant-Q cut: numerator has V/Q, denominator has 1/Q -> NO! That makes Q_den = Q = 1.0 -> narrow!)
# What if H(s) = (s^2 + (w0/Q)*s + w0^2) / (s^2 + (1/V)*(w0/Q)*s + w0^2) (numerator has 1/Q, denominator has (1/V)/Q -> WIDE!! Q_den = V*Q = 0.2512!!)
# CHECK THAT FORMULA RIGHT NOW!!
K = math.tan(math.pi * 10000.0 / 48000.0)
V = 10.0 ** (12.0 / 20.0) # 3.98107
Q = 1.0
# Boost: H_boost(s) = (s^2 + (V/Q)*s + 1) / (s^2 + (1/Q)*s + 1)
# Cut = 1 / H_boost(s) = (s^2 + (1/Q)*s + 1) / (s^2 + (V/Q)*s + 1) !!
# Bilinear transform: s -> (1 - z^-1)/(1 + z^-1) / K
# Num: 1 + (1/Q)*K + K^2, 2*(K^2 - 1), 1 - (1/Q)*K + K^2
# Den: 1 + (V/Q)*K + K^2, 2*(K^2 - 1), 1 - (V/Q)*K + K^2
a0 = 1.0 + (V/Q)*K + K*K
b0, b1, b2 = (1 + (1/Q)*K + K*K)/a0, 2*(K*K - 1)/a0, (1 - (1/Q)*K + K*K)/a0
a1, a2 = 2*(K*K - 1)/a0, (1 - (V/Q)*K + K*K)/a0
print("\n  Check Constant-Q Boost-Inverse Peaking H_cut = (s^2 + s/Q + 1)/(s^2 + V*s/Q + 1):")
for f, m in meas_de:
    pred = eval_bq_db(b0, b1, b2, a1, a2, f, 48000.0)
    print(f"    f={f:5d} Hz: meas={m:+7.3f} dB  pred={pred:+7.3f} dB  diff={m-pred:+6.3f}")

# Also test same formula at Q=1 with f0 unwarped or with A = 10^(G/40) vs V = 10^(G/20), AND test DeEsser Q=2.0 on oracle!
print("\n  Check if DeEsser is INSIDE 2x OS (at 96kHz) or OUTSIDE (at 48kHz) when os=1:")
# Measure |H_pre(16000 Hz)| and |H_pre(20000 Hz)| with os=0 vs os=1!
for os_m in [0, 1]:
    for f in [10000, 14000, 16000]:
        M = 512
        def run_a(A):
            s = array.array("f", [0.0] * (M * 2))
            for i in range(M):
                v = A * math.cos(2 * math.pi * f * i / 48000.0)
                s[i*2] = v; s[i*2+1] = v
            ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, os_m), ("ControlFreakHF", 19, 12), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
            o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
            re = im = 0.0
            for i in range(256, 512):
                w = 0.5 * (1.0 - math.cos(2*math.pi*(i-256)/256.0))
                ang = 2 * math.pi * f * i / 48000.0
                re += w * o[i*2] * math.cos(ang); im -= w * o[i*2] * math.sin(ang)
            return math.hypot(re, im) / A
        g_lo = run_a(0.001); g_hi = run_a(0.15)
        drop = 1.0 - g_hi / g_lo
        print(f"    os={os_m} f={f:5d} Hz: drop={drop:.6f}")
