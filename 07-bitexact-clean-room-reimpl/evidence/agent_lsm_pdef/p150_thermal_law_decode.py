"""Probe 150: Decode exact soft-zone law, hard-cut law, 2nd hard cut, and cooldown release!"""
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

def run_x(x4, ch, extra_ov=None):
    ex = extra_ov or []
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + ex)
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off + ex)
    yc = y[ch::4]; y0c = y0[ch::4]
    nblk = len(yc) // BS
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

def make_seg_sine(ch, freq, segs):
    """segs = list of (n_blocks, amp)"""
    N = sum(nb for nb, _ in segs) * BS
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    pos = 0
    for nb, amp in segs:
        for _ in range(nb * BS):
            x4[4 * pos + ch] = amp * math.sin(w * pos)
            pos += 1
    return x4

print("=== 1. CONSTANT-TEMPERATURE HOLD TEST in soft zone (Rth_mag=0, Tw 4kHz) ===")
# For Tw 4kHz: P(amp=0.25) = 1.2760W -> P(a) = 20.416 * a^2
# To hold T_vc = 130.0 C (dTv = 80.0 C): P_eq = 80 / 140 = 0.57143 W -> amp_eq = sqrt(0.57143 / 20.416) = 0.16730
# Heat at amp=0.25 for 165 blocks -> reaches ~130 C, then hold at amp=0.173 (compensating g~0.965 -> 0.173*0.965 = 0.167!)
x_hold = make_seg_sine(2, 4000.0, [(165, 0.25), (300, 0.1735)])
g_hold = run_x(x_hold, 2, [("LSM", 19461, 0.0)])
# Simulate exact T_vc
P0 = 1.2760 / (0.25 ** 2)
a_vc = math.exp(-DT / pv[19460])
dTv = 0.0
prev = 1.0
for b in range(len(g_hold)):
    amp = 0.25 if b < 165 else 0.1735
    P_b = P0 * ((amp * g_hold[b]) ** 2)
    dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
    T = 50.0 + dTv
    if b in (137, 156, 164, 165, 166, 170, 200, 250, 300, 350, 400, 450) or abs(g_hold[b] - prev) > 0.002:
        print(f"  b={b:3d}: g={g_hold[b]:.6f} (dg={g_hold[b]-prev:+.6f})  T={T:7.3f}C")
    prev = g_hold[b]

print("\n=== 2. Check ACTUAL FastReleaseTime (1048577) & SlowReleaseTime (1048578) & TempRate (1048603) ===")
x_cool = make_seg_sine(2, 4000.0, [(280, 0.25), (200, 0.01)])
for label, ex in [
    ("default", []),
    ("FastRel=50ms  (1048577=50)",     [("LSM", 1048577, 50.0)]),
    ("SlowRel=5000  (1048578=5000)",   [("LSM", 1048578, 5000.0)]),
    ("SlowRel=20000 (1048578=20000)",  [("LSM", 1048578, 20000.0)]),
    ("TempRate=0.1  (1048603=0.1)",    [("LSM", 1048603, 0.1)]),
    ("TempRate=0.25 (1048603=0.25)",   [("LSM", 1048603, 0.25)]),
    ("TempRate=0.5  (1048603=0.5)",    [("LSM", 1048603, 0.5)]),
    ("TempRate=1.0  (1048603=1.0)",    [("LSM", 1048603, 1.0)]),
]:
    g = run_x(x_cool, 2, ex)
    print(f"  {label:32s}: b128={g[128]:.5f} b185={g[185]:.5f} b195={g[195]:.5f} b280={g[280]:.5f} b380={g[380]:.5f} b475={g[475]:.5f}")

print("\n=== 3. Check 2nd hard cut vs Rth_mag (0, 50, 100, 200, 400) on Tw 4k@0.25 ===")
x_long = make_seg_sine(2, 4000.0, [(500, 0.25)])
for rm in [0.0, 50.0, 100.0, 200.0, 400.0]:
    g = run_x(x_long, 2, [("LSM", 19461, rm)])
    # Find all drops > 0.004
    drops = []
    for b in range(2, len(g)):
        if g[b] < g[b-1] - 0.004:
            drops.append((b, g[b]))
    # Compute Foster T_vc and dTm at those drops
    a_m = math.exp(-DT / pv[19462])
    dTv = dTm = 0.0
    T_at = {}
    for b in range(len(g)):
        P_b = P0 * ((0.25 * g[b]) ** 2)
        dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
        dTm = a_m * dTm + (1.0 - a_m) * rm * P_b
        T_at[b] = (50.0 + dTv + dTm, dTv, dTm)
    # Show post-1st-hard drops (g < 0.90)
    hd = [(b, gv, T_at[b][0], T_at[b][2]) for b, gv in drops if gv < 0.90]
    s = "  ".join(f"b{b}:{gv:.4f}(T={t:.2f},dm={dm:.2f})" for b, gv, t, dm in hd[:8])
    print(f"  Rth_mag={rm:5.1f}: {s}")

print("\n=== 4. Check cooldown release rate vs T_vc (step down to 0.01 after 1-node hard cut!) ===")
x_c1 = make_seg_sine(2, 4000.0, [(230, 0.25), (350, 0.01)])
g_c1 = run_x(x_c1, 2, [("LSM", 19461, 0.0)])
dTv = 0.0
for b in range(len(g_c1)):
    amp = 0.25 if b < 230 else 0.01
    P_b = P0 * ((amp * g_c1[b]) ** 2)
    dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
    T = 50.0 + dTv
    if b >= 225 and (b % 20 == 0 or b in (229, 230, 231)):
        dg = g_c1[b] - g_c1[b-1]
        dg_db = 20.0 * math.log10(g_c1[b] / g_c1[b-1]) if g_c1[b-1] > 0 else 0.0
        print(f"  b={b:3d}: g={g_c1[b]:.6f}  dg/blk={dg:+.7f} ({dg_db:+.6f} dB/blk = {dg_db/DT:+.4f} dB/s)  T={T:7.3f}C")
