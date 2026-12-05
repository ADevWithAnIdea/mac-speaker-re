"""Probe 157: Find exact trigger condition for b=239 (dg jump) and b=396 (2nd hard cut)!"""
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
    return g

def find_events(ch, freq, amp, dur_s, ex=None):
    g = run_gains(ch, freq, amp, dur_s, ex)
    # Find b_h1 (first big drop > 0.05), b_dgjump (dg doubles while releasing), b_h2 (second big drop > 0.02)
    b_h1 = next((b for b in range(2, len(g)) if g[b] < g[b-1] - 0.05), -1)
    # Find first dg jump after b_h1 + 10
    b_dg = -1
    if b_h1 > 0:
        for b in range(b_h1 + 15, len(g) - 1):
            dg0 = g[b-1] - g[b-2]
            dg1 = g[b] - g[b-1]
            if dg0 > 1e-6 and dg1 > 1.5 * dg0 and dg1 < 0.001:
                b_dg = b
                break
    b_h2 = -1
    if b_h1 > 0:
        for b in range(b_h1 + 30, len(g)):
            if g[b] < g[b-1] - 0.02:
                b_h2 = b
                break
    return g, b_h1, b_dg, b_h2

print("=== 1. Sweep b_h1, b_dg_jump, b_h2 across params ===")
for label, ch, freq, amp, dur, ex in [
    ("Tw 4k@0.25 base",          2, 4000.0, 0.25, 3.0, []),
    ("Tw 4k@0.25 Rm=0 (1-node)", 2, 4000.0, 0.25, 3.0, [("LSM", 19461, 0.0)]),
    ("Tw 4k@0.25 Rm=100",        2, 4000.0, 0.25, 3.0, [("LSM", 19461, 100.0)]),
    ("Tw 4k@0.25 Rm=400",        2, 4000.0, 0.25, 3.0, [("LSM", 19461, 400.0)]),
    ("Tw 4k@0.25 Tv=0.735",      2, 4000.0, 0.25, 3.0, [("LSM", 19460, 0.735)]),
    ("Tw 4k@0.25 Tm=26",         2, 4000.0, 0.25, 3.0, [("LSM", 19462, 26.0)]),
    ("Tw 4k@0.40 base",          2, 4000.0, 0.40, 2.5, []),
    ("Tw 4k@0.40 Rm=0",          2, 4000.0, 0.40, 2.5, [("LSM", 19461, 0.0)]),
    ("Wf 1k@0.85 base",          0, 1000.0, 0.85, 4.0, []),
    ("Wf 1k@0.85 Rm=0",          0, 1000.0, 0.85, 4.0, [("LSM", 18437, 0.0)]),
    ("Wf 521@0.85 base",         0,  521.0, 0.85, 4.5, []),
]:
    g, b1, bdg, b2 = find_events(ch, freq, amp, dur, ex)
    g1 = g[b1+10] if b1 > 0 else 1.0
    g2_pre = g[b2-1] if b2 > 0 else 1.0
    g2 = g[b2] if b2 > 0 else 1.0
    print(f"  {label:26s}: b_h1={b1:3d} (g1={g1:.4f})  b_dg={bdg:4d} (dt1={bdg-b1 if bdg>0 else -1:4d})  b_h2={b2:4d} (dt2={b2-b1 if b2>0 else -1:4d}, {g2_pre:.4f}->{g2:.4f})")

print("\n=== 2. Check sample-by-sample waveform inside b=396 (Tw 4k@0.25)! Is it a 160-samp ramp?! ===")
N = 405 * BS
x4 = array("f", [0.0] * (4 * N))
w = 2.0 * math.pi * 4000.0 / SR
for i in range(N): x4[4*i+2] = 0.25 * math.sin(w * i)
y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t)[2::4]
y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off)[2::4]
pts = [(k, y[396*256+k]/y0[396*256+k]) for k in range(256) if abs(y0[396*256+k]) > 0.18]
sel = [pts[i] for i in range(0, len(pts), max(1, len(pts)//12))] + [pts[-1]]
print("  b=396:", "  ".join(f"k={k:3d}:{v:.5f}" for k, v in sel))

print("\n=== 3. Check ALL other global/ch2 PIDs that might affect b_h2 (e.g. ClosedLoop*, TempRate, etc.) ===")
# Check if any unknown PID in hi=1024 or hi=1036 has non-obvious effect!
for k, v in sorted(praw.items()):
    if (k >> 10) in (1024, 1034, 1036) and v["name"] not in (
        "Bypass", "UseFastPeakSampleControl", "ControlSamplePeak", "ControlDisplacement",
        "ControlVelocity", "ControlPower", "ControlTemperature", "CompensateResonators",
    ):
        if any(s in v["name"] for s in ("Temp", "Power", "Slow", "Heat", "Cool", "Rate", "Head", "Room", "Limit")):
            if (k >> 10) != 1034:
                print(f"  pid={k} {v['name']:36s} val={v['val']}")
