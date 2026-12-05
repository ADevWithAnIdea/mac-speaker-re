import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024

# 1. Exact clean-room probe of g_rel waterfilling on 2-tone burst:
# Block 0..15: 600 Hz (Band 2) loud -> pushes g[2] down to ~0.20!
# Block 16..31: 160 Hz (Band 0, amp=0.15) + 600 Hz (Band 2, amp=0.05) -> both active while g[2] is releasing!
# Measure exact g[0] and g[2] at b=16, 17, 18, 20, 24 with FastRel=200 vs FastRel=1!
N = 32 * 256
z = [0.0]*N
x0 = []
for n in range(N):
    if n < 16*256:
        x0.append(0.18 * math.sin(2*math.pi*600*n/SR))
    else:
        x0.append(0.18 * math.sin(2*math.pi*160*n/SR) + 0.06 * math.sin(2*math.pi*600*n/SR))
inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", z), array.array("f", z)])
yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]

print("=== 1. 2-TONE HANDOFF PROBE (Band2 loud b0..15 -> Band0+Band2 b16..31, IgnLo=0, MaxAtt=30) ===")
for frel in [1.0, 200.0, 1000.0]:
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0),("LSM",1048577,frel),("LSM",1048594,100.0)]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    row = []
    for b in [15, 17, 18, 20, 24, 30]:
        i0, i1 = b*256+160, (b+1)*256
        g0 = math.hypot(sum(yo[k]*math.cos(2*math.pi*160*k/SR) for k in range(i0,i1)), sum(yo[k]*math.sin(2*math.pi*160*k/SR) for k in range(i0,i1))) / max(math.hypot(sum(yu[k]*math.cos(2*math.pi*160*k/SR) for k in range(i0,i1)), sum(yu[k]*math.sin(2*math.pi*160*k/SR) for k in range(i0,i1))), 1e-9)
        g2 = math.hypot(sum(yo[k]*math.cos(2*math.pi*600*k/SR) for k in range(i0,i1)), sum(yo[k]*math.sin(2*math.pi*600*k/SR) for k in range(i0,i1))) / max(math.hypot(sum(yu[k]*math.cos(2*math.pi*600*k/SR) for k in range(i0,i1)), sum(yu[k]*math.sin(2*math.pi*600*k/SR) for k in range(i0,i1))), 1e-9)
        row.append(f"b{b}:({g0:.3f},{g2:.3f})")
    print(f"  FastRel={frel:6.1f}: " + "  ".join(row))

# 2. Check system_sounds b=18..22 with MaxAtt=11 dB: sweep MaxAtt = 6, 8, 10, 11, 12, 14, 16, 20, 30!
print("\n=== 2. system_sounds b=18..22 (VelOnly, CR=1) SWEEP MaxAtt = 8..30 dB ===")
p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
Nc = 26 * 256; zc = array.array("f", [0.0]*Nc)
inp_c = oracle.interleave([chs[0][:Nc], chs[1][:Nc], zc, zc])
yu_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="off"), 4)[0]
for ma in [8.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0, 30.0]:
    ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),("LSM",P0+22,ma),("LSM",P1+22,ma)]
    yo_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    gs = []
    for b in range(17, 24):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu_c[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo_c[k]**2 for k in range(i0,i1))/256)
        gs.append(f"b{b}:{ro/ru:.3f}")
    print(f"  MaxAtt={ma:4.1f} (min={10**(-ma/20):.3f}): " + " ".join(gs))
