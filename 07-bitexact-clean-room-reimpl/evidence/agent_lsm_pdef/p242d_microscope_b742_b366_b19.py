import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024

def snr_db(ref, got):
    return 10*math.log10(sum(r*r for r in ref)/max(sum((r-g)**2 for r,g in zip(ref,got)), 1e-30))

for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    N = len(chs[0]); z = array.array("f", [0.0]*N)
    inp = oracle.interleave([chs[0], chs[1], z, z])
    print(f"\n=== {cap} (ch2=0, VelOnly) ABLATION ===")
    for lbl, extra in [
        ("CR=1, MaxAtt=11, IgnLo=1", []),
        ("CR=0, MaxAtt=11, IgnLo=1", [("LSM",1048587,0.0)]),
        ("CR=1, MaxAtt=30, IgnLo=1", [("LSM",P0+22,30.0),("LSM",P1+22,30.0)]),
        ("CR=0, MaxAtt=30, IgnLo=1", [("LSM",1048587,0.0),("LSM",P0+22,30.0),("LSM",P1+22,30.0)]),
        ("CR=1, MaxAtt=30, IgnLo=0", [("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",P0+23,0.0),("LSM",P1+23,0.0)]),
        ("CR=0, MaxAtt=30, IgnLo=0", [("LSM",1048587,0.0),("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",P0+23,0.0),("LSM",P1+23,0.0)]),
        ("CR=0, MaxAtt=30, FastRel=1", [("LSM",1048587,0.0),("LSM",P0+22,30.0),("LSM",P1+22,30.0),("LSM",1048577,1.0),("LSM",1048594,1.0)]),
    ]:
        ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)] + extra
        yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
        ps = oracle.get_box_params("AID37_general", "LSM")
        for _, pid, val in ovs:
            if pid in ps: ps[pid]["val"] = val
        st = Stage10bLSMPdef.from_lsm_params(ps)
        yg = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)[0]
        print(f"  {lbl:30s}: ch0 SNR = {snr_db(yo, yg):6.2f} dB")
