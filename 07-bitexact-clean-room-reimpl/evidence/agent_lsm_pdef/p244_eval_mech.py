import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024

def snr_db(ref, got):
    return 10*math.log10(sum(r*r for r in ref)/max(sum((r-g)**2 for r,g in zip(ref,got)), 1e-30))

def eval_case(name, inp, ovs, sl=None):
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=list(ovs)), 4)[0]
    ps = oracle.get_box_params("AID37_general", "LSM")
    for _, pid, val in ovs:
        if pid in ps: ps[pid]["val"] = val
    st = Stage10bLSMPdef.from_lsm_params(ps)
    yg = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)[0]
    if sl:
        s = snr_db(yo[sl[0]:sl[1]], yg[sl[0]:sl[1]])
    else:
        s = snr_db(yo, yg)
    print(f"  {name:38s}: {s:6.2f} dB")
    return s

# 1. VelOnly 521 Hz (full & steady)
N = 16384; z = [0.0]*N
x521 = [0.30*math.sin(2*math.pi*521*n/SR) for n in range(N)]
inp521 = oracle.interleave([array.array("f", x521), array.array("f", z), array.array("f", z), array.array("f", z)])
ovs_v = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)]
eval_case("VelOnly 521Hz CR=0 (full)", inp521, ovs_v)
eval_case("VelOnly 521Hz CR=0 (steady)", inp521, ovs_v, (8192, 16384))

# 2. 2-tone handoff (p242g: Band2 loud -> Band0+Band2, IgnLo=0, MaxAtt=30)
Nh = 32*256; zh = [0.0]*Nh
xh = [0.18*math.sin(2*math.pi*600*n/SR) if n < 16*256 else 0.18*math.sin(2*math.pi*160*n/SR)+0.06*math.sin(2*math.pi*600*n/SR) for n in range(Nh)]
inph = oracle.interleave([array.array("f", xh), array.array("f", zh), array.array("f", zh), array.array("f", zh)])
eval_case("2-tone handoff (IgnLo=0, MA=30)", inph, ovs_v + [("LSM",P0+22,30.0),("LSM",P0+23,0.0),("LSM",P0+24,0.0)])

# 3. 160Hz + 600Hz IgnLo=1 (p242b)
xm = [0.25*math.sin(2*math.pi*160*n/SR) + 0.02*math.sin(2*math.pi*600*n/SR) for n in range(N)]
inpm = oracle.interleave([array.array("f", xm), array.array("f", z), array.array("f", z), array.array("f", z)])
eval_case("160Hz+600Hz (IgnLo=1, MA=30)", inpm, ovs_v + [("LSM",P0+22,30.0),("LSM",P0+23,1.0)])

# 4. PeakOnly 2-tone (start=512)
xp2 = [0.0 if n < 512 else 0.70*(math.sin(2*math.pi*450*n/SR)+math.sin(2*math.pi*900*n/SR)) for n in range(N)]
inpp2 = oracle.interleave([array.array("f", xp2), array.array("f", z), array.array("f", z), array.array("f", z)])
eval_case("PeakOnly 2-tone (450+900)", inpp2, [("LSM",1048587,0.0),("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,0.0)])

# 5. Real captures unmasked (ch2=ch3=0)
for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    Nc = len(chs[0]); zc = array.array("f", [0.0]*Nc)
    inpc = oracle.interleave([chs[0], chs[1], zc, zc])
    ovs_vo = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)]
    eval_case(f"{cap[:13]} ch2=0 VelOnly MA=11", inpc, ovs_vo)
    eval_case(f"{cap[:13]} ch2=0 VelOnly MA=30", inpc, ovs_vo + [("LSM",P0+22,30.0),("LSM",P1+22,30.0)])
    if "system" in cap:
        eval_case(f"{cap[:13]} ch2=0 IgnLo=0 MA=30", inpc, ovs_vo + [("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",P0+23,0.0),("LSM",P1+23,0.0)])
