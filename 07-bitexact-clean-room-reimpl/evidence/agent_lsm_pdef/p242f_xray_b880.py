import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024
p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)

# Slice just blocks 860..895 (35 blocks = 8960 samples!) so it's super fast and clean!
b0, b1 = 860, 895
N = (b1 - b0) * 256
c0 = chs[0][b0*256:b1*256]; c1 = chs[1][b0*256:b1*256]; z = array.array("f", [0.0]*N)

def run_slice(ch1_zero=False, extra_ovs=()):
    inp = oracle.interleave([c0, z if ch1_zero else c1, z, z])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",P0+23,0.0),("LSM",P1+23,0.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    ps = oracle.get_box_params("AID37_general", "LSM")
    for _, pid, val in ovs:
        if pid in ps: ps[pid]["val"] = val
    st = Stage10bLSMPdef.from_lsm_params(ps)
    yg = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)[0]
    return yu, yo, yg

for lbl, ch1z, ex in [
    ("ch1=orig, FastRel=200", False, []),
    ("ch1=ZERO, FastRel=200", True,  []),
    ("ch1=ZERO, FastRel=1, LowRel=1", True, [("LSM",1048577,1.0),("LSM",1048594,1.0)]),
]:
    yu, yo, yg = run_slice(ch1z, ex)
    print(f"\n=== {lbl} ===")
    for bi in range(15, 25): # b = 875..884
        i0, i1 = bi*256, (bi+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
        # Spectrum at 160, 400, 600, 900, 2000 Hz
        g_or = []; g_gt = []; bu = []
        for fc in [160, 400, 600, 900, 2000]:
            w = 2*math.pi*fc/SR
            def a(s): return math.hypot(sum(s[k]*math.cos(w*k) for k in range(i0,i1)), sum(s[k]*math.sin(w*k) for k in range(i0,i1)))/128.0
            au, ao, ag = a(yu), a(yo), a(yg)
            bu.append(round(au,3))
            g_or.append(round(ao/au,3) if au>0.005 else -1.0)
            g_gt.append(round(ag/au,3) if au>0.005 else -1.0)
        print(f"  b={b0+bi}: u={ru:.4f} or={ro:.4f}({ro/max(ru,1e-9):.3f}) got={rg:.4f}({rg/max(ru,1e-9):.3f}) | g_or={g_or} | g_gt={g_gt} | u={bu}")
