import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")

def snr_db(ref, got):
    sp = sum(r*r for r in ref)
    ep = sum((r-g)*(r-g) for r, g in zip(ref, got))
    return 10.0 * math.log10(sp / max(ep, 1e-30))

for cap in ("system_sounds_v100_Pdef", "music_synth_v100_Pdef", "sweep_m6_v100_Pdef", "bass_sines_v100_Poff"):
    cap_dir = oracle.CAPTURES_DIR / cap
    in_p = cap_dir / "09_ControlFreak.f32"
    if not in_p.exists(): continue
    inp = oracle.read_f32(in_p)
    if (cap_dir / "10_LSM.f32").exists() and cap.endswith("_Pdef"):
        ref = oracle.read_f32(cap_dir / "10_LSM.f32")
    else:
        ref = oracle.run_box("LSM", inp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    st = Stage10bLSMPdef.from_lsm_params(params)
    got = st.process_interleaved(inp, in_ch=4, block_size=512)
    rc = oracle.deinterleave(ref, 4); gc = oracle.deinterleave(got, 4); ic = oracle.deinterleave(inp, 4)
    print(f"\n=== {cap} (overall SNR = {snr_db(ref, got):.2f} dB, ch0={snr_db(rc[0], gc[0]):.2f}, ch1={snr_db(rc[1], gc[1]):.2f}, ch2={snr_db(rc[2], gc[2]):.2f}) ===")
    for ch in (0, 2):
        if ch == 2 and snr_db(rc[2], gc[2]) > 80: continue
        n_blk = len(rc[ch]) // 256
        blk_errs = []
        for b in range(n_blk):
            i0, i1 = b*256, (b+1)*256
            ep = sum((rc[ch][k] - gc[ch][k])**2 for k in range(i0, i1))
            sp = sum(rc[ch][k]**2 for k in range(i0, i1))
            e_ch2 = sum(ic[2][k]**2 for k in range(i0, i1))
            blk_errs.append((ep, b, math.sqrt(sp/256), math.sqrt(ep/256), math.sqrt(e_ch2/256)))
        tot_ep = sum(x[0] for x in blk_errs)
        blk_errs.sort(reverse=True)
        cum = 0.0
        print(f"  -- ch{ch} top 8 worst blocks --")
        for ep, b, rrms, erms, c2rms in blk_errs[:8]:
            cum += ep
            i0, i1 = b*256, (b+1)*256
            grms = math.sqrt(sum(gc[ch][k]**2 for k in range(i0, i1)) / 256)
            print(f"    blk={b:4d}: err_share={100*ep/max(tot_ep,1e-30):5.1f}% (cum={100*cum/max(tot_ep,1e-30):5.1f}%) ref_rms={rrms:.4f} got_rms={grms:.4f} (ratio={grms/max(rrms,1e-9):.3f}) err_rms={erms:.4f} ch2_rms={c2rms:.4f}")
