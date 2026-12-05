"""Probe 149: Isolate exact thermal controller formula (soft zone, hard cut, 2nd hard cut, cooldown)."""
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

def run_gains(ch, freq, amp, dur_s, cool_s=0.0, extra_ov=None):
    n1 = int(round(dur_s * SR / BS)) * BS
    n2 = int(round(cool_s * SR / BS)) * BS
    N = n1 + n2
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(n1):
        x4[4 * i + ch] = amp * math.sin(w * i)
    for i in range(n1, N):
        x4[4 * i + ch] = 0.01 * math.sin(w * i)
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

def Z_sp(freq, hi_sp):
    rdc = pv[(hi_sp << 10) | 1]
    bl  = pv[(hi_sp << 10) | 4]
    mms = pv[(hi_sp << 10) | 5] * 1e-3
    rms = pv[(hi_sp << 10) | 6]
    kms = pv[(hi_sp << 10) | 7]
    w = 2.0 * math.pi * freq
    Zm = complex(rms, w * mms - kms / w)
    Ze = complex(rdc, 0.0) + (bl * bl) / Zm
    rle2 = pv[(hi_sp << 10) | 15]
    le   = pv[(hi_sp << 10) | 16]
    le2  = pv[(hi_sp << 10) | 17]
    jwL2 = complex(0.0, w * le2)
    Ze += complex(0.0, w * le) + (jwL2 * rle2) / (jwL2 + rle2)
    return Ze

def sim_T(ch, freq, amp, g, rth_mag_ov=None):
    is_tw = (ch >= 2)
    hi_sp = 7 if is_tw else 6
    hi_th = 19 if is_tw else 18
    vgain = pv[(1034 + ch) * 1024]
    rth_vc  = pv[(hi_th << 10) | 3]
    tau_vc  = pv[(hi_th << 10) | 4]
    rth_mag = pv[(hi_th << 10) | 5] if rth_mag_ov is None else rth_mag_ov
    tau_mag = pv[(hi_th << 10) | 6]
    t_amb   = pv[(hi_th << 10) | 7]
    Ze = Z_sp(freq, hi_sp)
    re_inv = (1.0 / Ze).real
    # Undelayed input power at unit gain
    P_unit = ((amp * vgain) ** 2 / 2.0) * re_inv
    a_vc = math.exp(-DT / tau_vc)
    a_mag = math.exp(-DT / tau_mag)
    dTv = dTm = 0.0
    T = []
    # Note: output gain g[b] is observed at block b; in pipeline, g applied at block b-1
    for b in range(len(g)):
        g_eff = g[b]
        P_b = P_unit * (g_eff * g_eff)
        dTv = a_vc * dTv + (1.0 - a_vc) * rth_vc * P_b
        dTm = a_mag * dTm + (1.0 - a_mag) * rth_mag * P_b
        T.append((t_amb + dTv + dTm, dTv, dTm, P_unit))
    return T

print("=== 1. Inspect EVERY block around 2nd hard cut on Tw 4k@0.25 (b=390..405) ===")
g25, _, _ = run_gains(2, 4000.0, 0.25, 2.5)
T25 = sim_T(2, 4000.0, 0.25, g25)
for b in list(range(126, 132)) + list(range(183, 198)) + list(range(392, 404)):
    print(f"  b={b:3d}: g={g25[b]:.6f}  T_vc={T25[b][0]:7.3f} (dTv={T25[b][1]:6.3f} dTm={T25[b][2]:5.3f})")

print("\n=== 2. 1-node (Rth_mag=0, pid 19461=0) sweep of amp, T_soft, T_hard, T_headroom on Tw 4kHz ===")
# Note ch2 thermal limit PIDs: hi = 1036 -> 1036*1024 = 1060864
# Check exact lo offsets for ch2 thermal limits:
for k, v in sorted(praw.items()):
    if (k >> 10) == 1036 and ("Temp" in v["name"] or "Release" in v["name"]):
        print(f"  ch2 pid={k} lo={k&1023:2d} {v['name']:32s} val={v['val']}")
for k, v in sorted(praw.items()):
    if (k >> 10) == 1024 and ("Temp" in v["name"] or "Release" in v["name"] or "Attack" in v["name"]):
        print(f"  glob pid={k} lo={k&1023:2d} {v['name']:32s} val={v['val']}")

for label, amp, ex in [
    ("1-node amp=0.20", 0.20, [("LSM", 19461, 0.0)]),
    ("1-node amp=0.25", 0.25, [("LSM", 19461, 0.0)]),
    ("1-node amp=0.35", 0.35, [("LSM", 19461, 0.0)]),
    ("1-node amp=0.50", 0.50, [("LSM", 19461, 0.0)]),
    ("1-node amp=0.25 Tsoft=110", 0.25, [("LSM", 19461, 0.0), ("LSM", 1060868, 110.0)]),
    ("1-node amp=0.25 Thard=145", 0.25, [("LSM", 19461, 0.0), ("LSM", 1060867, 145.0)]),
    ("1-node amp=0.25 Thead=0",   0.25, [("LSM", 19461, 0.0), ("LSM", 1060890, 0.0)]),
    ("1-node amp=0.25 Thead=10",  0.25, [("LSM", 19461, 0.0), ("LSM", 1060890, 10.0)]),
]:
    g, _, _ = run_gains(2, 4000.0, amp, 2.5, 0.0, ex)
    T = sim_T(2, 4000.0, amp, g, rth_mag_ov=0.0)
    steps = []
    prev = 1.0
    for b in range(2, len(g)):
        if g[b] < prev - 0.003:
            steps.append((b, g[b], T[b][0]))
        prev = g[b]
    # Also final steady gain
    P_u = T[0][3]
    g_end = g[-1]
    T_eq_end = 50.0 + 140.0 * (g_end * g_end * P_u)
    s_str = "  ".join(f"b{b}:{gv:.4f}@{tv:.2f}C" for b, gv, tv in steps[:10])
    print(f"  {label:28s}: {s_str}  | end g={g_end:.5f} (Teq={T_eq_end:.2f}C)")

print("\n=== 3. Check what controls the cooldown release rate (SlowReleaseTime? FastReleaseTime? TemperatureAttack/Release?) ===")
for label, ex in [
    ("default", []),
    ("FastRel=0.05 (1048590=0.05)", [("LSM", 1048590, 0.05)]),
    ("SlowRel=5.0  (1048591=5.0)",  [("LSM", 1048591, 5.0)]),
    ("SlowRel=60.0 (1048591=60.0)", [("LSM", 1048591, 60.0)]),
    ("TempRate=0.5 (1048603=0.5)",  [("LSM", 1048603, 0.5)]),
]:
    g, _, _ = run_gains(2, 4000.0, 0.25, 1.5, 1.0, ex)
    print(f"  {label:30s}: b128={g[128]:.5f} b185={g[185]:.5f} b195={g[195]:.5f} b280={g[280]:.5f} b350={g[350]:.5f} b460={g[460]:.5f}")
