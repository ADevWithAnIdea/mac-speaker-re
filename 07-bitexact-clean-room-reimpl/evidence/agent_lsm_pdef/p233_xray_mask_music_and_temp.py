import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
          ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0)]

# 1. Inspect where the remaining error lives in TempOnly tweeter (35.13 dB) & TempOnly woofer (38.38 dB)!
for lbl, Nt, ch, make_fn in [
    ("Tweeter 4kHz", int(6.0*SR), 2, lambda i: (0.01*math.sin(2*math.pi*1000*i/SR), (0.25 if i<int(3*SR) else 0.01)*math.sin(2*math.pi*4000*i/SR))),
    ("Woofer 1kHz",  int(8.0*SR), 0, lambda i: ((0.85 if i<int(6*SR) else 0.05)*math.sin(2*math.pi*1000*i/SR), 0.01*math.sin(2*math.pi*4000*i/SR))),
]:
    x = array.array("f", [0.0]*(Nt*4))
    for i in range(Nt):
        v0, v2 = make_fn(i)
        x[i*4+0] = v0; x[i*4+2] = v2
    yu = oracle.deinterleave(oracle.run_box("LSM", x, 4, block_size=512, protection="off", overrides=[("LSM", 1048587, 0.0)]), 4)[ch]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, 4, block_size=512, protection="default", overrides=ov_tmp), 4)[ch]
    ym = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp).process_interleaved(x, 4, block_size=512), 4)[ch]
    n_blk = Nt // 256
    errs = []
    for b in range(n_blk):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        rm = math.sqrt(sum(ym[k]**2 for k in range(i0,i1))/256)
        ep = sum((yo[k]-ym[k])**2 for k in range(i0,i1))
        errs.append((ep, b, ro/max(ru,1e-9), rm/max(ru,1e-9)))
    tot = sum(e[0] for e in errs)
    errs.sort(reverse=True)
    print(f"\n=== {lbl}: top 6 worst blocks ===")
    for ep, b, go, gm in errs[:6]:
        print(f"  b={b:4d}: share={100*ep/tot:5.1f}%  g_or={go:.5f}  g_my={gm:.5f}  diff={gm-go:+.5f}")

# 2. Inspect music_synth_v100 and system_sounds_v100 top worst blocks with current 640-hop masking!
for cap in ("system_sounds_v100_Pdef", "music_synth_v100_Pdef"):
    cap_dir = oracle.CAPTURES_DIR / cap
    inp = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
    ref = oracle.read_f32(cap_dir / "10_LSM.f32")
    got = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(inp, 4, block_size=512)
    rc, gc, ic = oracle.deinterleave(ref, 4), oracle.deinterleave(got, 4), oracle.deinterleave(inp, 4)
    n_blk = len(rc[0]) // 256
    errs = []
    for b in range(n_blk):
        i0, i1 = b*256, (b+1)*256
        ep = sum((rc[0][k]-gc[0][k])**2 for k in range(i0,i1))
        rr = math.sqrt(sum(rc[0][k]**2 for k in range(i0,i1))/256)
        rg = math.sqrt(sum(gc[0][k]**2 for k in range(i0,i1))/256)
        c2 = math.sqrt(sum(ic[2][k]**2 for k in range(i0,i1))/256)
        errs.append((ep, b, rr, rg, c2))
    tot = sum(e[0] for e in errs)
    errs.sort(reverse=True)
    print(f"\n=== {cap} ch0 top 6 worst blocks ===")
    for ep, b, rr, rg, c2 in errs[:6]:
        print(f"  b={b:4d}: share={100*ep/tot:5.1f}%  ref={rr:.4f}  got={rg:.4f}  ratio={rg/max(rr,1e-9):.3f}  ch2={c2:.4f}")
