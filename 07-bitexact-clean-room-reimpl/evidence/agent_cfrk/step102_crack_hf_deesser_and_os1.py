"""Step 102: Crack BOTH ControlFreakHF sub-blocks:
1) 2x Oversampling (os_mode=1):
   - Expose exact window w[n] = OS1_HALF[n] / (0.375 * sinc(3*n/8)) (Kaiser beta? Blackman? Hann?)
   - Compare exact autocorrelation h*h against oracle(flavor=0, de=0, os=1, A=0.5)!
   - Test analytical Kaiser-windowed sinc (beta sweep) & vDSP_conv vs vDSP_convD on HF sat_only os=1 de=0!
2) DeEsser (param 19=12 dB @ 10 kHz, Q=1):
   - Compare analytical Q_pole_3pt (double vs float32 coeffs, double vs float32 state, vDSP_biquadD vs TDF-II vs DF-I)
     on BOTH flavor=0 de=12 impulse AND HF sat_only os=0 de=12 (full 64k + system_sounds)!
"""
import array
import ctypes
import math
import struct
import subprocess
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# PART 1: EXPOSE THE EXACT ANALYTICAL 49-TAP 2x OS FIR WINDOW!
# =========================================================================
OS1_HALF = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000005,
]

print("=== 1A. EXPOSE WINDOW w[n] = OS1_HALF[n] / (0.375 * sinc(3*n/8)) ===")
def i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 30):
        term *= (x / (2.0 * k)) ** 2
        s += term
    return s

w_obs = {}
for n in range(25):
    if n % 8 == 0 and n > 0: continue
    sc = 0.375 if n == 0 else math.sin(math.pi * 3.0 * n / 8.0) / (math.pi * n)
    w_obs[n] = OS1_HALF[n] / sc
    if n <= 23:
        # Compare to Kaiser, Blackman, Hann, Hamming, Blackman-Harris!
        r = n / 24.0
        w_hann = 0.5 * (1.0 + math.cos(math.pi * r))
        w_blk  = 0.42 + 0.50 * math.cos(math.pi * r) + 0.08 * math.cos(2.0 * math.pi * r)
        print(f"  n={n:2d}: w_obs={w_obs[n]:.7f} | hann={w_hann:.7f} | blackman={w_blk:.7f}")

# Fit Kaiser beta on w_obs[1..23] (allowing N=49 -> M=24 OR M=25)!
for M in [24.0, 24.5, 25.0]:
    best_b = (1e9, 0.0, 0.0)
    for bi in range(400, 1200):
        beta = bi * 0.01
        d = i0(beta)
        # check ratio w_obs[n] / (i0(beta*sqrt(1-(n/M)^2))/d)
        ws = [i0(beta * math.sqrt(max(0.0, 1.0 - (n / M)**2))) / d for n in range(24)]
        # normalize DC gain of windowed sinc!
        h = [(0.375 if n == 0 else math.sin(math.pi * 3.0 * n / 8.0) / (math.pi * n)) * ws[n] for n in range(24)] + [0.0]
        dc = h[0] + 2.0 * sum(h[1:])
        h_n = [x / dc for x in h]
        err = max(abs(h_n[n] - OS1_HALF[n]) for n in range(25))
        if err < best_b[0]: best_b = (err, beta, dc)
    print(f"  Kaiser M={M}: best beta={best_b[1]:.2f}, max_tap_err={best_b[0]:.3e}, raw_dc={best_b[2]:.8f}")

# Refine Kaiser beta finely for M=24 and M=25!
for M in [24.0, 25.0]:
    best_b = (1e9, 0.0)
    for bi in range(5000, 10000):
        beta = bi * 0.001
        d = i0(beta)
        ws = [i0(beta * math.sqrt(max(0.0, 1.0 - (n / M)**2))) / d for n in range(25)]
        h = [(0.375 if n == 0 else math.sin(math.pi * 3.0 * n / 8.0) / (math.pi * n)) * ws[n] for n in range(25)]
        dc = h[0] + 2.0 * sum(h[1:])
        err = max(abs(h[n]/dc - OS1_HALF[n]) for n in range(25))
        if err < best_b[0]: best_b = (err, beta)
    print(f"  Fine Kaiser M={M}: best beta={best_b[1]:.4f}, max_tap_err={best_b[0]:.3e}")

# Also test exact oracle impulse response of flavor=0, de=0, os=1 (A=0.5 at frame 100)!
print("\n=== 1B. EXACT ORACLE AUTOCORRELATION (flavor=0, de=0, os=1, A=0.5) ===")
ov_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
         ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
sig = [0.0] * 512; sig[100] = 0.5
inp = oracle.interleave([array.array("f", sig), array.array("f", sig)])
out = oracle.run_box("ControlFreakHF", inp, 2, block_size=512, overrides=ov_os)
# Note 24-sample latency -> center of impulse response is at frame 124!
# Gain is 0.5 * (h_up * h_dn)[2k] (at 48 kHz = even lags of 96 kHz autocorrelation, times 2 from zero-stuffing!)
h49 = [OS1_HALF[abs(i - 24)] for i in range(49)]
# Wait: upsampler has gain 2 (2*h49), downsampler has h49, evaluated at even 96kHz lags 2*m -> g_48[m] = 2 * sum_j h49[j] * h49[j + 2*m]!
max_ac_err = 0.0
for m in range(-24, 25):
    ref_v = out[(124 + m) * 2] / 0.5 # divide by A=0.5!
    sim_v = 2.0 * sum(h49[j] * h49[j + 2*m] for j in range(49) if 0 <= j + 2*m < 49)
    err = sim_v - ref_v
    if abs(err) > max_ac_err: max_ac_err = abs(err)
    if abs(m) <= 6 or abs(err) > 1e-7:
        print(f"  lag m={m:+3d}: oracle={ref_v:+.10f} sim(OS1_HALF)={sim_v:+.10f} err={err:+.3e}")
print(f"  MAX autocorrelation error of current OS1_HALF = {max_ac_err:.3e}")

# Also test Kaiser M=24 / M=25 autocorrelation directly against oracle!
for M, beta in [(24.0, 6.0), (24.0, 6.5), (24.0, 7.0), (24.0, 7.5), (24.0, 8.0), (24.0, 8.5), (25.0, 7.5), (25.0, 8.0), (25.0, 8.5)]:
    d = i0(beta)
    ws = [i0(beta * math.sqrt(max(0.0, 1.0 - (n / M)**2))) / d for n in range(25)]
    h = [(0.375 if n == 0 else math.sin(math.pi * 3.0 * n / 8.0) / (math.pi * n)) * ws[n] for n in range(25)]
    dc = h[0] + 2.0 * sum(h[1:])
    hk = [h[abs(i - 24)] / dc for i in range(49)]
    me = max(abs(2.0 * sum(hk[j]*hk[j+2*m] for j in range(49) if 0 <= j+2*m < 49) - out[(124+m)*2]/0.5) for m in range(-24, 25))
    if me < 1e-4:
        print(f"  Kaiser(M={M}, beta={beta:.2f}): max_ac_err = {me:.3e}")

# Also test exact fc sweep + Kaiser beta sweep against oracle autocorrelation!
print("\n=== 1C. FINE 2D SEARCH (fc, beta) FOR KAISER-SINC vs ORACLE AUTOCORRELATION ===")
best_k = (1e9, 0, 0, 0, 0)
ref_ac = [out[(124 + m) * 2] / 0.5 for m in range(-24, 25)]
for M in [24.0, 25.0]:
    for fc_khz in [18.0]:
        for bi in range(600, 900, 5):
            beta = bi * 0.01
            d = i0(beta)
            ws = [i0(beta * math.sqrt(max(0.0, 1.0 - (n / M)**2))) / d for n in range(25)]
            h = [(2.0*fc_khz/96.0 if n == 0 else math.sin(2.0*math.pi*fc_khz/96.0 * n) / (math.pi * n)) * ws[n] for n in range(25)]
            dc = h[0] + 2.0 * sum(h[1:])
            hk = [h[abs(i - 24)] / dc for i in range(49)]
            me = max(abs(2.0 * sum(hk[j]*hk[j+2*m] for j in range(49) if 0 <= j+2*m < 49) - ref_ac[m+24]) for m in range(-24, 25))
            if me < best_k[0]: best_k = (me, M, fc_khz, beta, dc)
print(f"  Best Kaiser(fc=18kHz): M={best_k[1]}, beta={best_k[3]:.2f}, max_ac_err={best_k[0]:.3e}, raw_dc={best_k[4]:.8f}")

# Check Blackman / Blackman-Harris / Nuttall / Hamming / Hann / Lanczos / Chebyshev!
for wname, wfn in [
    ("Hann M=24",       lambda n: 0.5*(1+math.cos(math.pi*n/24))),
    ("Hann M=25",       lambda n: 0.5*(1+math.cos(math.pi*n/25))),
    ("Blackman M=24",   lambda n: 0.42+0.5*math.cos(math.pi*n/24)+0.08*math.cos(2*math.pi*n/24)),
    ("Blackman M=25",   lambda n: 0.42+0.5*math.cos(math.pi*n/25)+0.08*math.cos(2*math.pi*n/25)),
    ("ExBlackman M=24", lambda n: (7938+9240*math.cos(math.pi*n/24)+1430*math.cos(2*math.pi*n/24))/18608),
    ("ExBlackman M=25", lambda n: (7938+9240*math.cos(math.pi*n/25)+1430*math.cos(2*math.pi*n/25))/18608),
    ("BH4 M=24",        lambda n: 0.35875+0.48829*math.cos(math.pi*n/24)+0.14128*math.cos(2*math.pi*n/24)+0.01168*math.cos(3*math.pi*n/24)),
    ("BH4 M=25",        lambda n: 0.35875+0.48829*math.cos(math.pi*n/25)+0.14128*math.cos(2*math.pi*n/25)+0.01168*math.cos(3*math.pi*n/25)),
]:
    h = [(0.375 if n == 0 else math.sin(math.pi*3*n/8)/(math.pi*n)) * wfn(n) for n in range(25)]
    dc = h[0] + 2.0 * sum(h[1:])
    hk = [h[abs(i-24)] / dc for i in range(49)]
    me = max(abs(2.0 * sum(hk[j]*hk[j+2*m] for j in range(49) if 0 <= j+2*m < 49) - ref_ac[m+24]) for m in range(-24, 25))
    print(f"  {wname:18s}: max_ac_err = {me:.3e}")
