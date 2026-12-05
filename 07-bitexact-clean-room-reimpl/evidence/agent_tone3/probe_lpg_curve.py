"""Measure Oracle's EXACT bs=1, bs=4, bs=8 DC gain curve of lp_g across G = 0.50..1.00 (fine steps around 0.60..0.75!)
using decoupled Tone2 Slot 0 (f0=12000 Hz, Q=0.5, exact 0-error BP!),
AND test whether 03_Tone1 blk 821..822 dG=-0.00664 is 100% explained by lp_g's bs=8 sawtooth!
"""
import array
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

def solo_t2_slot0(g_db):
    ov = []
    for s in range(25):
        base = 14 + s * 10
        if s == 0:
            ov.extend([
                ("Tone2", base + 0, 3.0),
                ("Tone2", base + 1, 15.0),
                ("Tone2", base + 2, float(g_db)),
                ("Tone2", base + 3, 12000.0),
                ("Tone2", base + 4, 0.5),
                ("Tone2", base + 5, 100.0),
                ("Tone2", base + 6, -60.0),
                ("Tone2", base + 7, 1.0),  # L only!
            ])
        else:
            ov.append(("Tone2", base + 0, 1.0))
    ov.extend([("Tone2", 616, 0.0), ("Tone2", 617, 0.0), ("Tone2", 618, 0.0)])
    return ov

# L = 0.5 * cos(pi/2*n + pi/4) (exact |L|=0.35355339), R = 0.5 * sin(pi/2*n + pi/4) (orthogonal, -6 dB >> -60 dB!)
# Wait: BP(12k, Q=0.5)(L) = L EXACTLY for n >= 2, so outL[n] = G[n] * L[n] BIT-EXACTLY!
N = 32768
buf = array.array("f", [0.0] * (2 * N))
for n in range(N):
    buf[2 * n]     = 0.5 * math.cos(0.5 * math.pi * n + 0.25 * math.pi)
    buf[2 * n + 1] = 0.5 * math.sin(0.5 * math.pi * n + 0.25 * math.pi)

print(f"{'g_in':>8s} ({'g_db':>7s}) | {'bs=1':>10s} | {'bs=4':>10s} | {'bs=8':>10s} | {'bs8/gin':>9s}")
for g_in in [0.50, 0.60, 0.62, 0.64, 0.645, 0.650, 0.655, 0.66, 0.68, 0.70, 0.728, 0.75, 0.80, 0.90, 1.00]:
    g_db = 20.0 * math.log10(g_in)
    ov = solo_t2_slot0(g_db)
    vals = []
    for bs in [1, 4, 8]:
        y = oracle.run_box("Tone2", buf, in_ch=2, block_size=bs, mvsc=0.0, overrides=ov)
        # Exact G = mean(yL[n] / L[n]) over last 64 samples!
        g_est = sum(y[2 * n] / buf[2 * n] for n in range(N - 64, N)) / 64.0
        vals.append(g_est)
    print(f"{g_in:8.5f} ({g_db:+7.3f}) | {vals[0]:10.7f} | {vals[1]:10.7f} | {vals[2]:10.7f} | {vals[2]/g_in:9.7f}")
