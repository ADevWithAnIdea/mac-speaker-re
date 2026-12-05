"""Probe 152: Crack the last 3 thermal mysteries in one fast shot!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
BS = 256
DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}

ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]
ov_off = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]

def run_gains(ch, freq, amp, dur_s, extra_ov=None):
    N = int(round(dur_s * SR / BS)) * BS
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(N):
        x4[4 * i + ch] = amp * math.sin(w * i)
    ex = extra_ov or []
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + ex)
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off + ex)
    yc = y[ch::4]; y0c = y0[ch::4]
    nblk = N // BS
    g = [1.0] * nblk
    for b in range(nblk):
        num = den = 0.0
        base = b * BS
        for k in range(180, 256):
            u = y0c[base + k]
            num += yc[base + k] * u
            den += u * u
        if den > 1e-10:
            g[b] = num / den
    return g, yc, y0c

print("=== 1. What controls g0 at b_soft? Sweep T_amb, Rth_vc, Tau_vc, AttackTime, Rth_mag (Tw 4k@0.25) ===")
for label, ex in [
    ("base (1-node, Rm=0)",          [("LSM", 19461, 0.0)]),
    ("1-node T_amb=20 (19463=20)",   [("LSM", 19461, 0.0), ("LSM", 19463, 20.0)]),
    ("1-node T_amb=80 (19463=80)",   [("LSM", 19461, 0.0), ("LSM", 19463, 80.0)]),
    ("1-node Rth_vc=280 (19459=280)",[("LSM", 19461, 0.0), ("LSM", 19459, 280.0)]),
    ("1-node Tau_vc=0.5 (19460=0.5)",[("LSM", 19461, 0.0), ("LSM", 19460, 0.5)]),
    ("1-node Tau_vc=5.0 (19460=5.0)",[("LSM", 19461, 0.0), ("LSM", 19460, 5.0)]),
    ("1-node Attack=1ms (1048593=1)",[("LSM", 19461, 0.0), ("LSM", 1048593, 1.0)]),
    ("1-node Attack=10ms(1048593=10)",[("LSM", 19461, 0.0), ("LSM", 1048593, 10.0)]),
]:
    g, _, _ = run_gains(2, 4000.0, 0.25, 3.0, ex)
    drops = [(b, round(g[b], 6)) for b in range(2, len(g)) if g[b] < g[b-1] - 0.002]
    print(f"  {label:32s}: {drops[:6]}")

print("\n=== 2. Why did TempRate=1.0 depend on Rth_mag?! Sweep Rth_mag & Tau_mag with TR=1.0 ===")
for label, ex in [
    ("Rm=0   Tm=52  TR=1.0", [("LSM", 19461, 0.0),   ("LSM", 1048603, 1.0)]),
    ("Rm=1   Tm=52  TR=1.0", [("LSM", 19461, 1.0),   ("LSM", 1048603, 1.0)]),
    ("Rm=10  Tm=52  TR=1.0", [("LSM", 19461, 10.0),  ("LSM", 1048603, 1.0)]),
    ("Rm=50  Tm=52  TR=1.0", [("LSM", 19461, 50.0),  ("LSM", 1048603, 1.0)]),
    ("Rm=200 Tm=52  TR=1.0", [("LSM", 19461, 200.0), ("LSM", 1048603, 1.0)]),
    ("Rm=200 Tm=5   TR=1.0", [("LSM", 19461, 200.0), ("LSM", 19462, 5.0),   ("LSM", 1048603, 1.0)]),
    ("Rm=200 Tm=500 TR=1.0", [("LSM", 19461, 200.0), ("LSM", 19462, 500.0), ("LSM", 1048603, 1.0)]),
]:
    g, _, _ = run_gains(2, 4000.0, 0.25, 1.5, ex)
    b0 = next((b for b in range(2, len(g)) if g[b] < 0.999), -1)
    print(f"  {label:26s}: b0={b0:3d} g[b0]={g[b0]:.6f} g[b0+1]={g[b0+1]:.6f} g[b0+2]={g[b0+2]:.6f}")

print("\n=== 3. Check 2nd hard cut on Tw 4k@0.40 with MaxTempAtten=12 vs 24, AND check Rth_mag=200 vs 0 at 10s! ===")
for label, amp, dur, ex in [
    ("Tw 4k@0.40 MTA=12", 0.40, 2.5, [("LSM", 1060889, 12.0)]),
    ("Tw 4k@0.40 MTA=24", 0.40, 2.5, [("LSM", 1060889, 24.0)]),
    ("Tw 4k@0.40 MTA=36", 0.40, 2.5, [("LSM", 1060889, 36.0)]),
    ("Tw 4k@0.25 Rm=200 Tm=10", 0.25, 3.0, [("LSM", 19462, 10.0)]),
    ("Tw 4k@0.25 Rm=200 Tm=52 (10s)", 0.25, 10.0, []),
]:
    g, _, _ = run_gains(2, 4000.0, amp, dur, ex)
    drops = [(b, round(g[b], 5)) for b in range(2, len(g)) if g[b] < g[b-1] - 0.004]
    print(f"  {label:30s}: {drops}")

print("\n=== 4. Check EXACT sample-by-sample envelope inside b=128 (soft) and b=185 (hard) on Tw 4k@0.25! ===")
g, yc, y0c = run_gains(2, 4000.0, 0.25, 1.2)
for blk in [127, 128, 185]:
    print(f"  --- block {blk} (sample gain yc/y0c at peaks where |y0c|>0.15) ---")
    pts = []
    for k in range(256):
        idx = blk * 256 + k
        if abs(y0c[idx]) > 0.18:
            pts.append((k, yc[idx] / y0c[idx]))
    # Print every ~16 samples
    sel = [pts[i] for i in range(0, len(pts), max(1, len(pts)//12))] + ([pts[-1]] if pts else [])
    print("   ", "  ".join(f"k={k:3d}:{v:.5f}" for k, v in sel))
