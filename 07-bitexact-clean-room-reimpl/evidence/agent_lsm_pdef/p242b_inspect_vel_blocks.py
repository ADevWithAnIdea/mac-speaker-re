import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024
ps = oracle.get_box_params("AID37_general", "LSM")

print("=== 1. ALL VELOCITY / RELEASE / ATTACK PARAMS IN AID37_general ===")
for pid, info in sorted(ps.items()):
    nm = info["name"]
    if any(w in nm.lower() for w in ["vel", "rel", "att", "fast", "low", "band", "look", "link"]):
        if pid >= 1048576 or (P0 <= pid < P0+1024):
            print(f"  {pid:8d}: {nm:40s} = {info['val']}")

print("\n=== 2. CLEAN 2-TONE TEST: 160 Hz (HUGE!) + 600 Hz (SMALL!) WITH VelocityIgnoreLowBand=1 vs 0 ===")
N = 16384
# 160 Hz (Band 0) huge velocity, 600 Hz (Band 2) tiny velocity (below v_lim alone!)
x160_only = [0.25*math.sin(2*math.pi*160*n/SR) for n in range(N)]
x600_only = [0.02*math.sin(2*math.pi*600*n/SR) for n in range(N)]
x_mix     = [x160_only[n] + x600_only[n] for n in range(N)]
z = [0.0]*N

def probe_2tone(sig, extra_ovs=()):
    inp = oracle.interleave([array.array("f", sig), array.array("f", z), array.array("f", z), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    # Measure gain at 160 Hz and 600 Hz over steady blocks 30..50
    i0, i1 = 30*256, 50*256
    res = {}
    for fc in [160, 600]:
        w = 2*math.pi*fc/SR
        au = math.hypot(sum(yu[k]*math.cos(w*k) for k in range(i0,i1)), sum(yu[k]*math.sin(w*k) for k in range(i0,i1)))
        ao = math.hypot(sum(yo[k]*math.cos(w*k) for k in range(i0,i1)), sum(yo[k]*math.sin(w*k) for k in range(i0,i1)))
        res[fc] = ao / max(au, 1e-12)
    return res

print("  600Hz(0.02) alone (IgnoreLow=1):", probe_2tone(x600_only, [("LSM",P0+23,1.0)]))
print("  160Hz(0.25) alone (IgnoreLow=1):", probe_2tone(x160_only, [("LSM",P0+23,1.0)]))
print("  160Hz(0.25)+600Hz(0.02) IgnoreLow=1:", probe_2tone(x_mix, [("LSM",P0+23,1.0)]))
print("  160Hz(0.25)+600Hz(0.02) IgnoreLow=0:", probe_2tone(x_mix, [("LSM",P0+23,0.0)]))

print("\n=== 3. CHECK VelocityReleaseTime (1048600) vs FastReleaseTime (1048577) ON 600 Hz BURST ===")
# Burst of 600 Hz (0.20) for 2048 samples, then quiet 600 Hz (0.005) for 14336 samples
xb = [((0.20 if n < 4096 else 0.005)*math.sin(2*math.pi*600*n/SR)) for n in range(N)]
inp = oracle.interleave([array.array("f", xb), array.array("f", z), array.array("f", z), array.array("f", z)])
yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
for lbl, extra in [
    ("stock (Fast=50, VelRel=stock)", []),
    ("FastRel=200, VelRel=stock", [("LSM",1048577,200.0)]),
    ("FastRel=50,  VelRel=500",   [("LSM",1048600,500.0)]),
    ("FastRel=50,  VelRel=5",     [("LSM",1048600,5.0)]),
]:
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)] + extra
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    gs = []
    for b in [15, 18, 20, 22, 25, 30, 40]:
        i0, i1 = b*256+100, b*256+250
        gs.append(round(math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/sum(yu[k]**2 for k in range(i0,i1))), 4))
    print(f"  {lbl:32s}: g[b=15,18,20,22,25,30,40] = {gs}")

print("\n=== 4. INSPECT system_sounds_v100 VelOnly b=15..25 (stock 11dB vs MaxAtt=30) ===")
p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
Ncap = 30 * 256; zc = array.array("f", [0.0]*Ncap)
inp_c = oracle.interleave([chs[0][:Ncap], chs[1][:Ncap], zc, zc])
yu_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="off"), 4)[0]
for ma in [11.0, 30.0]:
    ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),("LSM",P0+22,ma),("LSM",P1+22,ma)]
    yo_c = oracle.deinterleave(oracle.run_box("LSM", inp_c, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    ps2 = oracle.get_box_params("AID37_general", "LSM")
    for _, pid, val in ovs:
        if pid in ps2: ps2[pid]["val"] = val
    st2 = Stage10bLSMPdef.from_lsm_params(ps2)
    yg_c = oracle.deinterleave(st2.process_interleaved(inp_c, 4, block_size=256), 4)[0]
    print(f"  -- MaxAtt = {ma:.0f} dB --")
    for b in range(15, 26):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu_c[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo_c[k]**2 for k in range(i0,i1))/256)
        rg = math.sqrt(sum(yg_c[k]**2 for k in range(i0,i1))/256)
        print(f"    b={b:2d}: u={ru:.4f}, or={ro:.4f} (g={ro/max(ru,1e-9):.3f}), got={rg:.4f} (g={rg/max(ru,1e-9):.3f})")
