"""Probe 154: Exact fit of g_soft(T), hard ramp, b=220..240 release jump, and b=396 2nd hard cut!"""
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

print("=== 1. Block-by-block dg[b] around b=195..250 on Tw 4k@0.25 (find exact block where dg jumps!) ===")
g = run_gains(2, 4000.0, 0.25, 2.5)
for b in range(195, 248):
    dg = g[b] - g[b-1]
    if b < 205 or (b % 2 == 0) or abs(dg - (g[b-1]-g[b-2])) > 5e-6:
        print(f"  b={b:3d}: g={g[b]:.7f}  dg={dg:+.7f}")

print("\n=== 2. Check UnlinkTemperatureGains (1048595) & ch0/ch2 cross-link!! ===")
# WAIT A SECOND! Remember UnlinkTemperatureGains = 0 (default)!!
# Does ch0/ch2 temperature link affect Tw 4k@0.25?! Test with 1048595=1!
g_ul = run_gains(2, 4000.0, 0.25, 2.5, [("LSM", 1048595, 1.0)])
diffs_ul = sum(1 for a, b in zip(g, g_ul) if abs(a-b) > 1e-6)
print(f"  UnlinkTemperatureGains=1 vs 0 diffs on ch2: {diffs_ul}")

print("\n=== 3. Check 2nd hard cut (b=396) vs Tau_vc (0.5, 1.47, 3.0) and Tau_mag (20, 52, 100) ===")
for label, ex in [
    ("base (Tv=1.47, Tm=52)", []),
    ("Tv=0.735 (half)",       [("LSM", 19460, 0.735)]),
    ("Tv=2.94  (double)",     [("LSM", 19460, 2.94)]),
    ("Tm=26    (half)",       [("LSM", 19462, 26.0)]),
    ("Tm=104   (double)",     [("LSM", 19462, 104.0)]),
    ("SlowRel=1e7 (no rel)",  [("LSM", 1048578, 1e7)]),
]:
    gt = run_gains(2, 4000.0, 0.25, 4.0, ex)
    hd = [(b, round(gt[b], 5)) for b in range(2, len(gt)) if gt[b] < gt[b-1] - 0.004 and gt[b] < 0.88]
    print(f"  {label:24s}: {hd[:10]}")

print("\n=== 4. Test EXACT g_soft(T) formula on 1-node amp=0.20, 0.25, Tsoft=110, Thard=145 ===")
# Hypothesis: Could g_soft(T) be related to (T - T_soft)/(T_hard - T_soft) OR power-ratio OR log-scale?
# Let's print (T, g, 1-g, -20*log10(g), 1/g^2 - 1) for 1-node amp=0.20 & 0.25 & Tsoft=110 & Thard=145!
rdc = pv[(7<<10)|1]; bl = pv[(7<<10)|4]; mms = pv[(7<<10)|5]*1e-3
rms = pv[(7<<10)|6]; kms = pv[(7<<10)|7]
rle2 = pv[(7<<10)|15]; le = pv[(7<<10)|16]; le2 = pv[(7<<10)|17]
w4 = 2.0*math.pi*4000.0
Ze = complex(rdc, 0.0) + (bl*bl)/complex(rms, w4*mms - kms/w4) + complex(0, w4*le) + (complex(0, w4*le2)*rle2)/(complex(0, w4*le2)+rle2)
vgain = pv[(1034+2)*1024]
P0 = ((vgain**2)/2.0) * (1.0/Ze).real
a_vc = math.exp(-DT / pv[19460])

for label, amp, ts, th, ex in [
    ("amp=0.20 Ts=120 Th=135", 0.20, 120, 135, [("LSM", 19461, 0.0)]),
    ("amp=0.25 Ts=120 Th=135", 0.25, 120, 135, [("LSM", 19461, 0.0)]),
    ("amp=0.25 Ts=110 Th=135", 0.25, 110, 135, [("LSM", 19461, 0.0), ("LSM", 1060868, 110.0)]),
    ("amp=0.25 Ts=120 Th=145", 0.25, 120, 145, [("LSM", 19461, 0.0), ("LSM", 1060867, 145.0)]),
]:
    gt = run_gains(2, 4000.0, amp, 2.5, ex)
    dTv = 0.0
    print(f"  --- {label} ---")
    for b in range(len(gt)):
        P_b = P0 * ((amp * gt[b])**2)
        dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
        T = 50.0 + dTv
        if b > 2 and gt[b] < gt[b-1] - 0.002 and gt[b] > 0.89:
            u = (T - ts) / (th - ts)
            db = -20.0 * math.log10(gt[b])
            print(f"    b={b:3d}: T={T:7.3f} u={u:6.3f} g={gt[b]:.6f} -dB={db:.4f} (1-g)={1-gt[b]:.5f} (1-g^2)={1-gt[b]**2:.5f}")
