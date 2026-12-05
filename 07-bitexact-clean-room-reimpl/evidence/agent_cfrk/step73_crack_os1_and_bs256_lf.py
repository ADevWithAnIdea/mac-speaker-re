"""Step 73:
1) Crack exact OS1_HALF[0..24] window (using w[24]=0.0011775 from subnormal 2.96e-40!)
   and test HF flavor=0 os=1 impulse & HF sat_only os=1 de=0!
2) Inspect bs=256 LF sat_only os=0 diffs (2,268 diffs -> exposes exact 1-2 ULP detector difference)!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. CRACK EXACT OS1_HALF[0..24] WINDOW (4-term cosine / Kaiser N=50..56 / vDSP)!
# =========================================================================
print("=== 1. CRACK EXACT OS1_HALF[0..24] WINDOW ===")
def bessel_i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 45):
        term *= (x * 0.5 / k) ** 2
        s += term
        if term < 1e-16 * s: break
    return s

OS1_init = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864,  0.0,         -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616,  0.0,          0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.0,
]

# Test Kaiser with half_n = 24.0, 24.5, 25.0, 25.5, 26.0, 26.5, 27.0!
for hn in [24.0, 24.5, 25.0, 25.5, 26.0, 26.5, 27.0]:
    best = (1e9, 0.0)
    for bi in range(800, 1500):
        beta = bi / 100.0
        i0b = bessel_i0(beta)
        h = []
        for n in range(25):
            t = n / hn
            w = bessel_i0(beta * math.sqrt(max(0.0, 1.0 - t*t))) / i0b
            s = 0.375 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * n)
            h.append(w * s)
        dc = h[0] + 2.0 * sum(h[1:])
        h = [v / dc for v in h]
        err = max(abs(h[n] - OS1_init[n]) for n in range(24) if n not in (8, 16))
        if err < best[0]: best = (err, beta)
    # Fine refine beta
    b0 = best[1]
    for bi in range(-100, 101):
        beta = b0 + bi * 0.0001
        i0b = bessel_i0(beta)
        h = []
        for n in range(25):
            t = n / hn
            w = bessel_i0(beta * math.sqrt(max(0.0, 1.0 - t*t))) / i0b
            s = 0.375 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * n)
            h.append(w * s)
        dc = h[0] + 2.0 * sum(h[1:])
        h = [v / dc for v in h]
        err = max(abs(h[n] - OS1_init[n]) for n in range(24) if n not in (8, 16))
        if err < best[0]: best = (err, beta)
    # Check w[24]
    w24 = bessel_i0(best[1] * math.sqrt(max(0.0, 1.0 - (24.0/hn)**2))) / bessel_i0(best[1])
    print(f"  Kaiser(half_n={hn:4.1f}): beta={best[1]:.4f}, max_tap_err={best[0]:.3e}, w[24]={w24:.6f}")

# Test 4-term Blackman-Harris / Nuttall windows at half_n = 24, 24.5, 25!
# Standard 4-term Blackman-Harris: [0.35875, 0.48829, 0.14128, 0.01168]
# Nuttall: [0.355768, 0.487396, 0.144232, 0.012604]
# Blackman-Nuttall: [0.3635819, 0.4891775, 0.1365995, 0.0106411]
# Exact Blackman: [7938/18608, 9240/18608, 1430/18608, 0]
for wname, cs in [
    ("Blackman-Harris",  [0.35875, 0.48829, 0.14128, 0.01168]),
    ("Nuttall",          [0.355768, 0.487396, 0.144232, 0.012604]),
    ("Blackman-Nuttall", [0.3635819, 0.4891775, 0.1365995, 0.0106411]),
    ("Exact-Blackman",   [7938/18608, 9240/18608, 1430/18608, 0.0]),
    ("Hann^2",           [0.375, 0.5, 0.125, 0.0]),
    ("Hann^3",           [0.3125, 0.46875, 0.1875, 0.03125]),
]:
    for hn in [24.0, 24.5, 25.0, 25.5]:
        h = []
        for n in range(25):
            t = n / hn
            w = sum(cs[k] * math.cos(k * math.pi * t) for k in range(len(cs)))
            s = 0.375 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * n)
            h.append(w * s)
        dc = h[0] + 2.0 * sum(h[1:])
        h = [v / dc for v in h]
        err = max(abs(h[n] - OS1_init[n]) for n in range(24) if n not in (8, 16))
        if err < 5e-4:
            print(f"  {wname:18s} (hn={hn:4.1f}): max_tap_err={err:.3e}")

# ALSO: Test directly on flavor=0 os=1 impulse with Kaiser(half_n=25.0, beta=10.85..10.90) & Blackman-Harris!
imp = array.array("f", [0.0]*(512*2))
imp[64*2] = 0.5; imp[64*2+1] = 0.5
ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_os = oracle.run_box("ControlFreakHF", imp, 2, block_size=512, overrides=ov_os0)

# Direct Gauss-Newton on OS1_HALF[0..23] (24 vars, u[24]=0, u[8]=0, u[16]=0 -> 22 non-zero vars!)
# Wait: EVEN BETTER — test Kaiser(half_n=25.5 or 25.0) AND test 4-term cosine fit to w[0..23]!!
# Linear least-squares fit of w[n] = c0 + c1*cos(pi*n/hn) + c2*cos(2*pi*n/hn) + c3*cos(3*pi*n/hn)!
print("\n  Fit 4-term cosine window to OS1_init / sinc(0.375*n):")
ws_obs = []
for n in range(24):
    if n in (8, 16): continue
    s = 0.375 if n == 0 else math.sin(math.pi * 0.375 * n) / (math.pi * n)
    ws_obs.append((n, OS1_init[n] / s))
for hn in [24.0, 24.5, 25.0, 25.5, 26.0]:
    # Normal equations 4x4
    A = [[0.0]*4 for _ in range(4)]; b = [0.0]*4
    for n, wv in ws_obs:
        t = n / hn
        row = [math.cos(k * math.pi * t) for k in range(4)]
        for i in range(4):
            b[i] += row[i] * wv
            for j in range(4): A[i][j] += row[i] * row[j]
    # Solve 4x4 Gaussian elimination
    M = [A[i] + [b[i]] for i in range(4)]
    for i in range(4):
        piv = M[i][i]
        for j in range(i, 5): M[i][j] /= piv
        for r in range(4):
            if r != i:
                f = M[r][i]
                for j in range(i, 5): M[r][j] -= f * M[i][j]
    cs = [M[i][4] for i in range(4)]
    max_e = max(abs(sum(cs[k]*math.cos(k*math.pi*n/hn) for k in range(4)) - wv) for n, wv in ws_obs)
    w24 = sum(cs[k]*math.cos(k*math.pi*24/hn) for k in range(4))
    print(f"    hn={hn:4.1f}: cs={[round(v, 7) for v in cs]}, max_w_err={max_e:.3e}, w24={w24:.6f}")

# =========================================================================
# 2. INSPECT bs=256 LF sat_only os=0 DIFFS (EXPOSES EXACT 1-2 ULP DETECTOR CAUSE!)
# =========================================================================
print("\n=== 2. INSPECT bs=256 LF sat_only os=0 DIFFS ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:65536], chs_in[1][:65536]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_256 = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=256, overrides=ov_lf_sat)

from stages.stage09_cfrk import Stage09ControlFreak
st_lf = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_limiter=0, enable_sat=1, os_mode=0, deesser_strength=0.0)
p_256 = st_lf.process_interleaved(in_lf, block_size=256)
print(f"  LF sat_only os=0 (bs=256, 65536 frames): {oracle.fmt_cmp('', oracle.compare_f32(r_256, p_256))}")
# Print WHICH 256-sample blocks have diffs!
for blk in range(65536 // 256):
    st = blk * 256
    c = oracle.compare_f32(r_256[st*2:(st+256)*2], p_256[st*2:(st+256)*2])
    if c["diffs"] > 0:
        print(f"    blk {blk:3d} [{st:5d}..{st+256:5d}): diffs={c['diffs']:3d}/512, max_ulp={c['max_ulp']}, max_abs={c['max_abs']:.2e}")
