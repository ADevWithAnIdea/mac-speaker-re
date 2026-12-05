import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P1 = 1035*1024; P2 = 1036*1024; P3 = 1037*1024

def snr_db(ref, got):
    ps = sum(r*r for r in ref)
    pe = sum((r-g)**2 for r, g in zip(ref, got))
    return 10.0*math.log10(ps / max(pe, 1e-30))

def run_cap_unmasked(cap, ovs=(), n_blocks=None):
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    N = len(chs[0]) if n_blocks is None else min(len(chs[0]), n_blocks*256)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([chs[0][:N], chs[1][:N], z, z])
    ref = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=list(ovs)), 4)
    ps = oracle.get_box_params("AID37_general", "LSM")
    for box, pid, val in ovs:
        if pid in ps: ps[pid]["val"] = val
    st = Stage10bLSMPdef.from_lsm_params(ps)
    got = oracle.deinterleave(st.process_interleaved(inp, 4, block_size=256), 4)
    return ref[0], got[0], chs[0][:N]

for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    print(f"\n================ {cap} (ch2=ch3=0, UNMASKED) ================")
    ref, got, x0 = run_cap_unmasked(cap)
    print(f"  Full stock (ch2=0):             ch0 SNR = {snr_db(ref, got):6.2f} dB")
    # Isolate Peak/Vel/Disp/Temp + MaxAtt=30!
    for lbl, ovs in [
        ("MaxAtt=30 (all ON)",  [("LSM",P0+22,30.0),("LSM",P1+22,30.0)]),
        ("Temp OFF",            [("LSM",1048584,0.0)]),
        ("VelOnly (stock 11dB)",[("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)]),
        ("VelOnly (MaxAtt=30)", [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0),("LSM",P0+22,30.0),("LSM",P1+22,30.0)]),
        ("DispOnly",            [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048584,0.0)]),
        ("PeakOnly",            [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,0.0)]),
    ]:
        r, g, _ = run_cap_unmasked(cap, ovs)
        print(f"  {lbl:24s}: ch0 SNR = {snr_db(r, g):6.2f} dB")

    # Find top-8 worst blocks in Full stock (ch2=0) and VelOnly (stock 11dB)!
    r_v, g_v, _ = run_cap_unmasked(cap, [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048584,0.0)])
    # Also run protection=off for unlim reference
    p = oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"
    raw = array.array("f"); raw.frombytes(p.read_bytes())
    chs = oracle.deinterleave(raw, 4)
    N = len(chs[0]); z = array.array("f", [0.0]*N)
    inp = oracle.interleave([chs[0], chs[1], z, z])
    unlim = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off"), 4)[0]

    nb = N // 256
    errs = []
    for b in range(nb):
        e = sum((r_v[k] - g_v[k])**2 for k in range(b*256, (b+1)*256))
        errs.append((e, b))
    errs.sort(reverse=True)
    tot_e = sum(e for e, _ in errs)
    print(f"\n  Top-8 worst blocks in VelOnly (stock 11dB), total err={tot_e:.4f}:")
    # Check spectrum in 5 bands (160, 400, 600, 900, 2000 Hz) via Goertzel/DFT on each worst block
    for e, b in errs[:8]:
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(unlim[k]**2 for k in range(i0,i1))/256)
        rr = math.sqrt(sum(r_v[k]**2 for k in range(i0,i1))/256)
        rg = math.sqrt(sum(g_v[k]**2 for k in range(i0,i1))/256)
        # Band gains around 160, 400, 600, 900, 2000 Hz
        bg_r = []; bg_g = []; bu = []
        for fc in [160, 400, 600, 900, 2000]:
            w = 2*math.pi*fc/SR
            def amp(sig):
                re = sum(sig[k]*math.cos(w*(k-i0)) for k in range(i0,i1))
                im = sum(sig[k]*math.sin(w*(k-i0)) for k in range(i0,i1))
                return math.hypot(re, im) / 128.0
            au, ar, ag = amp(unlim), amp(r_v), amp(g_v)
            bu.append(round(au, 3))
            bg_r.append(round(ar/au, 3) if au > 0.005 else -1.0)
            bg_g.append(round(ag/au, 3) if au > 0.005 else -1.0)
        print(f"    b={b:4d} ({100*e/tot_e:4.1f}%): rms u={ru:.3f} ref={rr:.3f} got={rg:.3f} | g_ref={bg_r} | g_got={bg_g} | u_band={bu}")
