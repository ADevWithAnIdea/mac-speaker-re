"""Step 25: Nail (1) exact OS=1 window to 0 ULP, (2) exact DeEsser filter formula to 0 ULP."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. EXTEND OS=1 WINDOW SEARCH (Kaiser beta=10..15, Gaussian, Dolph-Cheb) ===")
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_id)
h_id = [oid[i*2] for i in range(100, 149)]

def bessel_i0(x):
    s = 1.0; t = 1.0
    for k in range(1, 35):
        t *= (0.5 * x / k) ** 2
        s += t
    return s

def check_taps(taps, label=""):
    s = sum(taps)
    taps = [t / s for t in taps]
    h_pred = [2.0 * sum(taps[j] * taps[2*k - j] for j in range(49) if 0 <= 2*k - j < 49) for k in range(49)]
    err = max(abs(h_pred[k] - h_id[k]) for k in range(49))
    if label:
        print(f"  {label:36s}: max |h_pred - h_id| = {err:.3e}")
    return err, taps

# Test Kaiser for M in [24, 24.5, 25, 25.5, 26] and beta in 9..15
for M_rad in [24.0, 24.5, 25.0]:
    best = (1e9, 0.0)
    for b100 in range(950, 1500, 5):
        beta = b100 / 100.0
        i0b = bessel_i0(beta)
        taps = [0.375 * (1.0 if i==24 else math.sin(math.pi*0.375*(i-24))/(math.pi*0.375*(i-24))) * bessel_i0(beta*math.sqrt(max(0.0, 1.0-((i-24)/M_rad)**2)))/i0b for i in range(49)]
        err, _ = check_taps(taps)
        if err < best[0]:
            best = (err, beta)
    print(f"  Kaiser M={M_rad:4.1f}: best beta={best[1]:.3f}, max_h_err={best[0]:.3e}")

# Fine search around M=24, beta=10..12
for beta in [10.0, 10.2, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9, 11.0, 11.2, 11.5]:
    i0b = bessel_i0(beta)
    taps = [0.375 * (1.0 if i==24 else math.sin(math.pi*0.375*(i-24))/(math.pi*0.375*(i-24))) * bessel_i0(beta*math.sqrt(max(0.0, 1.0-((i-24)/24.0)**2)))/i0b for i in range(49)]
    check_taps(taps, f"Kaiser M=24 beta={beta:.2f}")

# Test Gaussian window exp(-0.5 * (n / sigma)^2)
best_g = (1e9, 0.0)
for s100 in range(400, 1200, 2):
    sig = s100 / 100.0
    taps = [0.375 * (1.0 if i==24 else math.sin(math.pi*0.375*(i-24))/(math.pi*0.375*(i-24))) * math.exp(-0.5*((i-24)/sig)**2) for i in range(49)]
    err, _ = check_taps(taps)
    if err < best_g[0]:
        best_g = (err, sig)
print(f"  Gaussian window: best sigma={best_g[1]:.3f}, max_h_err={best_g[0]:.3e}")

# Also test Kaiser with fc_norm slightly different from 0.375 (e.g. 0.370..0.380) and os_mode=2 (fc=17/48)!
# Wait: check exact log(w[n]) vs n^2 to see the shape of w[n]!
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
print("  Check g[24+n]/(0.375*sinc(0.375*n)) vs Kaiser(M=24, beta=10.55) and Blackman:")
for n in [0, 1, 2, 4, 6, 10, 12, 14, 18, 20, 22, 23]:
    sv = 1.0 if n == 0 else math.sin(math.pi*0.375*n)/(math.pi*0.375*n)
    w_obs = g[24 + n] / (0.375 * sv)
    w_k10 = bessel_i0(10.5 * math.sqrt(max(0.0, 1.0 - (n/24.0)**2))) / bessel_i0(10.5)
    print(f"    n={n:2d}: w_obs={w_obs:.8f}  kaiser(10.5)={w_k10:.8f}  ratio={w_obs/w_k10:.6f}")

print("\n=== 2. PROBE DE-ESSER AT f0=2000 Hz (NO NYQUIST WARPING!) AND f0=10000 Hz UP TO 23.5 kHz ===")
def measure_hpre_db(f, f0, Q, strength):
    M = 512
    def run_a(A):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = A * math.cos(2 * math.pi * f * i / 48000.0)
            s[i*2] = v; s[i*2+1] = v
        ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
              ("ControlFreakHF", 18, f0), ("ControlFreakHF", 19, strength), ("ControlFreakHF", 20, Q),
              ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
        o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
        re = im = 0.0
        for i in range(256, 512):
            w = 0.5 * (1.0 - math.cos(2*math.pi*(i-256)/256.0))
            ang = 2 * math.pi * f * i / 48000.0
            re += w * o[i*2] * math.cos(ang); im -= w * o[i*2] * math.sin(ang)
        return math.hypot(re, im) / A
    g_lo = run_a(0.001); g_hi = run_a(0.08)
    c1 = 1.011726737; c3 = 0.1534217
    drop = 1.0 - g_hi / g_lo
    hpre2 = drop / (0.75 * (c3 / c1) * (0.08**2 - 0.001**2))
    return 10.0 * math.log10(max(hpre2, 1e-12))

print("  (a) f0=2000 Hz, Q=1.0, strength=12 dB (check Q definition & shape!):")
for f in [500, 1000, 1500, 2000, 2500, 3000, 4000, 8000, 16000, 22000]:
    print(f"    f={f:5d} Hz: |H_pre| = {measure_hpre_db(f, 2000.0, 1.0, 12.0):+7.3f} dB")

print("  (b) f0=10000 Hz, Q=1.0, strength=12 dB near Nyquist (18..23.5 kHz):")
for f in [18000, 20000, 21000, 22000, 23000, 23500]:
    print(f"    f={f:5d} Hz: |H_pre| = {measure_hpre_db(f, 10000.0, 1.0, 12.0):+7.3f} dB")

print("  (c) f0=2000 Hz, Q=2.0 vs Q=0.5, strength=12 dB at f=1000 and 4000 Hz:")
for Q in [0.5, 1.0, 2.0]:
    print(f"    Q={Q}: f=1000->{measure_hpre_db(1000, 2000, Q, 12):+7.3f} dB, f=2000->{measure_hpre_db(2000, 2000, Q, 12):+7.3f} dB, f=4000->{measure_hpre_db(4000, 2000, Q, 12):+7.3f} dB")
