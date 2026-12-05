"""Step 4: Crack Saturator static curve + adaptive block-rate envelope (sat_only, os=0, de=0)."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, box="ControlFreakLF", bs=512, max_sat=1.0, flavor=1, thresh=-3.0, extra=None):
    ov = [
        (box, 14, 0),      # Enable limiter = 0
        (box, 16, 1),      # Enable output saturation = 1
        (box, 1, 0),       # OS mode = 0
        (box, 19, 0),      # DeEsser = 0
        (box, 10, flavor), # Saturation Flavor
        (box, 17, max_sat),# Max saturation
        (box, 3, thresh),  # Threshold (does saturator depend on Threshold?!)
    ]
    if extra:
        ov.extend(extra)
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

print("=== 1. DOES SATURATOR DEPEND ON THRESHOLD, MAX_SAT, OR INPUT LEVEL? ===")
# Single-block ramp from 0 to 2.0 in 512 frames (bs=512, block 0 only -> constant adaptive state!)
N = 512
ramp = array.array("f", [0.0] * (N * 2))
for i in range(N):
    x = (i / (N - 1)) * 2.0
    ramp[i*2] = x
    ramp[i*2+1] = x

for thresh in [-6.0, -3.0, 0.0, 6.0]:
    for max_sat in [0.0, 1.0, 6.0, 20.0]:
        out = run_sat(ramp, bs=512, max_sat=max_sat, thresh=thresh)
        # Check at x = 0.003914 (i=1), 0.10176 (i=26), 0.50098 (i=128), 1.00196 (i=256), 1.50294 (i=384), 2.0 (i=511)
        pts = [1, 26, 128, 256, 384, 511]
        vals = " ".join(f"x={ramp[p*2]:.3f}->y={out[p*2]:.6f}" for p in pts)
        print(f"  T={thresh:+4.1f} MS={max_sat:4.1f}: {vals}")

print("\n=== 2. EXACT POLYNOMIAL FIT IN BLOCK 0 (FRESH STATE, bs=512) ===")
# Use exact dyadic x values in block 0 so no adaptive change happens during block 0
xs = [2.0**-16, 2.0**-12, 2.0**-8, 2.0**-4, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0]
sig_x = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs):
    sig_x[i*2] = x
    sig_x[i*2+1] = 0.0

for thresh, max_sat in [(-3.0, 1.0), (-6.0, 6.0), (-3.0, 6.0), (-6.0, 1.0), (0.0, 6.0)]:
    out = run_sat(sig_x, bs=512, max_sat=max_sat, thresh=thresh)
    print(f"\n  Fresh Block 0 (T={thresh}, MS={max_sat}):")
    c1 = out[0] / xs[0]
    for i, x in enumerate(xs):
        y = out[i*2]
        # compute (c1*x - y) / x^3
        c3_est = (c1 * x - y) / (x**3) if x > 1e-4 else 0.0
        print(f"    x={x:10.6f}  y={y:12.9f}  y/x={y/x:11.8f}  (c1*x-y)/x^3={c3_est:12.8f}")

print("\n=== 3. ADAPTIVE ENVELOPE IN SATURATOR (STEP RESPONSES, bs=1) ===")
# Feed constant DC A for 2048 frames at bs=1, check c3(n) = (c1*x - y(n))/x^3 and onset frame!
for amp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 1.0]:
    sig_dc = array.array("f", [amp] * (2048 * 2))
    out = run_sat(sig_dc, bs=1, max_sat=1.0, thresh=-3.0)
    y0 = out[0]
    y_end = out[2047*2]
    # Find first frame where y != y0
    onset = next((i for i in range(1, 2048) if out[i*2] != y0), None)
    # Find first frame where y reaches steady state (within 1e-7 of y_end)
    settle = next((i for i in range(1, 2048) if abs(out[i*2] - y_end) < 1e-7), None)
    print(f"  T=-3 MS=1 amp={amp:4.1f} ({20*math.log10(amp):+5.1f} dB): y0={y0:.9f} y_end={y_end:.9f} onset={onset} settle={settle}")

print("\n=== 4. CHECK SATURATOR WITH T=-6 MS=6 AT amp=0.5, 0.8, 1.0 (bs=1) ===")
for amp in [0.2, 0.3, 0.5, 0.8, 1.0]:
    sig_dc = array.array("f", [amp] * (2048 * 2))
    out = run_sat(sig_dc, bs=1, max_sat=6.0, thresh=-6.0)
    y0 = out[0]
    y_end = out[2047*2]
    onset = next((i for i in range(1, 2048) if out[i*2] != y0), None)
    settle = next((i for i in range(1, 2048) if abs(out[i*2] - y_end) < 1e-7), None)
    print(f"  T=-6 MS=6 amp={amp:4.1f} ({20*math.log10(amp):+5.1f} dB): y0={y0:.9f} y_end={y_end:.9f} onset={onset} settle={settle}")
