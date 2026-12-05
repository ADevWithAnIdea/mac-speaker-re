"""Probe 153: Decode soft-zone P_in dependence, 0.9875 step, and 2nd hard cut mechanism!"""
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

def run_segs(ch, freq, segs, extra_ov=None):
    N = sum(nb for nb, _ in segs) * BS
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    pos = 0
    for nb, amp in segs:
        for _ in range(nb * BS):
            x4[4 * pos + ch] = amp * math.sin(w * pos)
            pos += 1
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

print("=== 1. STEP AMPLITUDE inside soft zone (1-node Rm=0, heat at 0.25 for 165 blks -> T~130C, then step!) ===")
for amp2 in [0.05, 0.15, 0.25, 0.40, 0.60]:
    g = run_segs(2, 4000.0, [(165, 0.25), (15, amp2)], [("LSM", 19461, 0.0)])
    print(f"  amp2={amp2:.2f}: b164={g[164]:.5f} b165={g[165]:.5f} b166={g[166]:.5f} b167={g[167]:.5f} b168={g[168]:.5f} b170={g[170]:.5f} b175={g[175]:.5f}")

print("\n=== 2. What happens between b=185 and b=405 on Tw 4k@0.25 (2-node)? Print every 15 blks! ===")
g2 = run_segs(2, 4000.0, [(420, 0.25)])
rdc = pv[(7<<10)|1]; bl = pv[(7<<10)|4]; mms = pv[(7<<10)|5]*1e-3
rms = pv[(7<<10)|6]; kms = pv[(7<<10)|7]
rle2 = pv[(7<<10)|15]; le = pv[(7<<10)|16]; le2 = pv[(7<<10)|17]
w4 = 2.0*math.pi*4000.0
Ze = complex(rdc, 0.0) + (bl*bl)/complex(rms, w4*mms - kms/w4) + complex(0, w4*le) + (complex(0, w4*le2)*rle2)/(complex(0, w4*le2)+rle2)
vgain = pv[(1034+2)*1024]
P0 = ((vgain**2)/2.0) * (1.0/Ze).real
a_vc = math.exp(-DT / pv[19460]); a_mg = math.exp(-DT / pv[19462])
dTv = dTm = 0.0
for b in range(len(g2)):
    P_b = P0 * ((0.25 * g2[b])**2)
    dTv = a_vc * dTv + (1.0 - a_vc) * 140.0 * P_b
    dTm = a_mg * dTm + (1.0 - a_mg) * 200.0 * P_b
    T = 50.0 + dTv + dTm
    if b in (185, 188, 195) or (195 < b < 410 and (b % 20 == 0 or abs(g2[b]-g2[b-1]) > 0.002)):
        print(f"  b={b:3d}: g={g2[b]:.6f} (dg={g2[b]-g2[b-1]:+.6f})  T={T:7.3f} (dTv={dTv:6.3f}, dTm={dTm:5.3f})")

print("\n=== 3. Step amp AFTER 1st hard cut on Tw 4k@0.25 (at b=210, step 0.25 -> amp2)! ===")
for amp2 in [0.25, 0.27, 0.30, 0.35, 0.40]:
    g = run_segs(2, 4000.0, [(210, 0.25), (30, amp2)])
    print(f"  amp2={amp2:.2f}: b209={g[209]:.5f} b210={g[210]:.5f} b211={g[211]:.5f} b212={g[212]:.5f} b213={g[213]:.5f} b215={g[215]:.5f} b220={g[220]:.5f} b235={g[235]:.5f}")

print("\n=== 4. Test EXACT power-limit vs temp-limit in 2-node: what is g at b=396 if we change T_soft (100,110,120,130) or T_hard (130,135,140)? ===")
for label, ex in [
    ("default (Ts=120,Th=135,Hd=5)", []),
    ("T_soft=100", [("LSM", 1060868, 100.0)]),
    ("T_soft=130", [("LSM", 1060868, 130.0)]),
    ("T_hard=130", [("LSM", 1060867, 130.0)]),
    ("T_hard=140", [("LSM", 1060867, 140.0)]),
    ("T_head=0",   [("LSM", 1060890, 0.0)]),
    ("T_head=10",  [("LSM", 1060890, 10.0)]),
    ("T_amb=70",   [("LSM", 19463, 70.0)]),
]:
    g = run_segs(2, 4000.0, [(600, 0.25)], ex)
    hd = [(b, round(g[b], 5)) for b in range(2, len(g)) if g[b] < g[b-1] - 0.004 and g[b] < 0.88]
    print(f"  {label:30s}: {hd}")
