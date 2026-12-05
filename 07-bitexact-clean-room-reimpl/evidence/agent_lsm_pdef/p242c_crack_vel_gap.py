import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024

def inspect_cap(cap, ma, blocks_to_show=None):
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    N = len(chs[0]); z = array.array("f", [0.0]*N)
    inp = oracle.interleave([chs[0], chs[1], z, z])
    ovs = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),
           ("LSM",P0+22,ma),("LSM",P1+22,ma)]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off"), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    ps = oracle.get_box_params("AID37_general", "LSM")
    for _, pid, val in ovs:
        if pid in ps: ps[pid]["val"] = val
    st = Stage10bLSMPdef.from_lsm_params(ps)
    yg = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)[0]

    nb = N // 256
    errs = sorted([(sum((yo[k]-yg[k])**2 for k in range(b*256,(b+1)*256)), b) for b in range(nb)], reverse=True)
    tot_e = sum(e for e, _ in errs)
    snr = 10*math.log10(sum(r*r for r in yo)/max(tot_e, 1e-30))
    print(f"\n=== {cap} VelOnly MaxAtt={ma:.0f} dB: SNR = {snr:.2f} dB (tot_e={tot_e:.4f}) ===")
    print("  Top-6 worst blocks:")
    for e, b in errs[:6]:
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
        print(f"    b={b:4d} ({100*e/tot_e:4.1f}%): u={ru:.4f}, or={ro:.4f} (g={ro/max(ru,1e-9):.3f}), got={rg:.4f} (g={rg/max(ru,1e-9):.3f})")

    if blocks_to_show:
        print(f"  Trace blocks {blocks_to_show[0]}..{blocks_to_show[-1]}:")
        for b in blocks_to_show:
            i0, i1 = b*256, (b+1)*256
            ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
            ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
            rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
            print(f"    b={b:4d}: u={ru:.4f} | or={ro:.4f} (g={ro/max(ru,1e-9):.4f}) | got={rg:.4f} (g={rg/max(ru,1e-9):.4f}) | err={math.sqrt(sum((yo[k]-yg[k])**2 for k in range(i0,i1))/256):.4f}")

inspect_cap("system_sounds_v100_Pdef", 11.0, range(14, 24))
inspect_cap("system_sounds_v100_Pdef", 30.0, range(900, 916))
inspect_cap("music_synth_v100_Pdef", 11.0, range(735, 748))
inspect_cap("music_synth_v100_Pdef", 30.0, range(735, 748))
