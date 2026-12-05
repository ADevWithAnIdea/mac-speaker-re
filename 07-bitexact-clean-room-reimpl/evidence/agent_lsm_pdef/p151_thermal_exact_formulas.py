"""Probe 151: Pin down exact soft-zone g(T), TempRate formula, 2nd hard cut, and cooldown!"""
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

# Exact Tw 4kHz P0
rdc = pv[(7<<10)|1]; bl = pv[(7<<10)|4]; mms = pv[(7<<10)|5]*1e-3
rms = pv[(7<<10)|6]; kms = pv[(7<<10)|7]
rle2 = pv[(7<<10)|15]; le = pv[(7<<10)|16]; le2 = pv[(7<<10)|17]
w4 = 2.0*math.pi*4000.0
Ze = complex(rdc, 0.0) + (bl*bl)/complex(rms, w4*mms - kms/w4) + complex(0, w4*le) + (complex(0, w4*le2)*rle2)/(complex(0, w4*le2)+rle2)
vgain = pv[(1034+2)*1024]
P0 = ((vgain**2)/2.0) * (1.0/Ze).real
a_vc = math.exp(-DT / pv[19460])
a_mg = math.exp(-DT / pv[19462])

print("=== 1. ULTRA-SLOW crawl across T_soft=120C (Rth_mag=0, amp=0.165 -> T_eq=127.8C) ===")
g_sl = run_gains(2, 4000.0, 0.165, 6.0, [("LSM", 19461, 0.0)])
dTv = 0.0
for b in range(len(g_sl)):
    P_b = P0 * ((0.165 * g_sl[b])**2)
    dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
    T = 50.0 + dTv
    if b > 2 and g_sl[b] < g_sl[b-1] - 0.002:
        print(f"  b={b:4d}: g={g_sl[b]:.6f}  prev={g_sl[b-1]:.6f}  T={T:7.3f}C")
print(f"  end b={len(g_sl)-1}: g={g_sl[-1]:.6f}  T={50+dTv:.3f}C")

print("\n=== 2. TempRate=1.0 across amp & T_soft/T_hard (Rth_mag=0) ===")
for label, amp, ex in [
    ("amp=0.20 TR=1.0", 0.20, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0)]),
    ("amp=0.25 TR=1.0", 0.25, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0)]),
    ("amp=0.35 TR=1.0", 0.35, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0)]),
    ("amp=0.50 TR=1.0", 0.50, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0)]),
    ("amp=0.25 TR=1.0 Tsoft=110", 0.25, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0), ("LSM", 1060868, 110.0)]),
    ("amp=0.25 TR=1.0 Thard=145", 0.25, [("LSM", 19461, 0.0), ("LSM", 1048603, 1.0), ("LSM", 1060867, 145.0)]),
]:
    g = run_gains(2, 4000.0, amp, 2.0, ex)
    b0 = next((b for b in range(2, len(g)) if g[b] < 0.999), -1)
    P_u = P0 * amp * amp
    g0 = g[b0] if b0 >= 0 else 1.0
    Teq0 = 50.0 + 140.0 * P_u * g0 * g0
    print(f"  {label:28s}: b0={b0:3d} g0={g0:.6f} (g0^2={g0*g0:.5f}, Teq0={Teq0:.2f}C)  b0+1={g[b0+1]:.5f} b0+2={g[b0+2]:.5f} end={g[-1]:.5f}")

print("\n=== 3. Long 2-node Tw 4k@0.25 (6.0s): see ALL hard cuts (2nd, 3rd, 4th...)! ===")
g_l = run_gains(2, 4000.0, 0.25, 6.0)
dTv = dTm = 0.0
for b in range(len(g_l)):
    P_b = P0 * ((0.25 * g_l[b])**2)
    dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
    dTm = a_mg * dTm + (1.0 - a_mg) * 200.0 * P_b
    T = 50.0 + dTv + dTm
    if b > 2 and g_l[b] < g_l[b-1] - 0.002:
        Teq_vc = 50.0 + dTm + 140.0 * P0 * (0.25 * g_l[b])**2
        print(f"  b={b:4d} (t={b*DT:5.3f}s): g={g_l[b]:.6f} (from {g_l[b-1]:.6f}, ratio={g_l[b]/g_l[b-1]:.5f})  T={T:7.3f} (dTv={dTv:6.3f}, dTm={dTm:6.3f}) Teq_vc={Teq_vc:7.3f}")

print("\n=== 4. Test if 2nd hard cut depends on MaxTemperatureAttenuation (12 vs 24 vs 36 dB)! ===")
for mta in [6.0, 12.0, 24.0, 36.0]:
    g = run_gains(2, 4000.0, 0.25, 3.0, [("LSM", 1060889, mta)])
    drops = [(b, round(g[b], 5)) for b in range(2, len(g)) if g[b] < g[b-1] - 0.004]
    print(f"  MaxTempAtten={mta:4.1f}dB: {drops}")
