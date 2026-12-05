import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")

def eval_zero_mask_capture(name):
    cap_path = oracle.CAPTURES_DIR / name / "09_ControlFreak.f32"
    x = oracle.read_f32(cap_path)
    chs = oracle.deinterleave(x, 4)
    # Mute ch2, ch3 -> ZERO tweeter masking!
    z = array.array("f", [0.0] * len(chs[0]))
    x_nomask = oracle.interleave([chs[0], chs[1], z, z])
    ovs = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
    ref = oracle.run_box("LSM", x_nomask, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ovs)
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    pred = st.process_interleaved(x_nomask, in_ch=4, block_size=512)
    r_ch = oracle.deinterleave(ref, 4)
    p_ch = oracle.deinterleave(pred, 4)
    u_ref = oracle.run_box("LSM", x_nomask, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    u_ch = oracle.deinterleave(u_ref, 4)
    res_all = oracle.compare_f32(ref, pred)
    r0 = oracle.compare_f32(r_ch[0], p_ch[0])
    r1 = oracle.compare_f32(r_ch[1], p_ch[1])
    print(f"{name:22s} VelOnly(ch2/3=0): ALL={res_all['snr_db']:6.2f} dB (max={res_all['max_abs']:.4f}) | ch0={r0['snr_db']:6.2f} dB, ch1={r1['snr_db']:6.2f} dB")
    # Inspect top 5 worst 256-sample blocks on ch0
    n_blk = len(r_ch[0]) // 256
    blks = []
    over_e = under_e = 0.0
    for b in range(n_blk):
        s0 = b * 256
        err = sum((r_ch[0][i] - p_ch[0][i])**2 for i in range(s0, s0+256))
        if err > 1e-10:
            rmsu = math.sqrt(sum(u_ch[0][i]**2 for i in range(s0, s0+256))/256)
            rmsr = math.sqrt(sum(r_ch[0][i]**2 for i in range(s0, s0+256))/256)
            rmsp = math.sqrt(sum(p_ch[0][i]**2 for i in range(s0, s0+256))/256)
            if rmsp < rmsr: over_e += err
            else: under_e += err
            blks.append((err, b, rmsu, rmsr, rmsp))
    tot_e = over_e + under_e + 1e-30
    print(f"   ch0 err breakdown: over-cut={100*over_e/tot_e:5.1f}%, under-cut={100*under_e/tot_e:5.1f}%")
    blks.sort(reverse=True)
    for err, b, ru, rr, rp in blks[:5]:
        print(f"   worst b={b:4d}: err_rms={math.sqrt(err/256):.5f}  u={ru:.4f}  ref={rr:.4f} (g={rr/(ru+1e-9):.3f})  pred={rp:.4f} (g={rp/(ru+1e-9):.3f})")

for cap in ("system_sounds_v100_Pdef", "music_synth_v100_Pdef", "speech_v100_Pdef"):
    eval_zero_mask_capture(cap)
