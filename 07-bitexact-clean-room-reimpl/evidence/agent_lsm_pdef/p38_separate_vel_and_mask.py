import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    vlim0_c0 = pval(1058825); vlim0_c1 = pval(1059849)
    ov_nomask = [
        ("LSM", 1058828, 100.0), ("LSM", 1058829, 110.0), ("LSM", 1058830, 120.0), ("LSM", 1058831, 130.0),
        ("LSM", 1059852, 100.0), ("LSM", 1059853, 110.0), ("LSM", 1059854, 120.0), ("LSM", 1059855, 130.0),
    ]

    print("=== 1. Separate Velocity Core error vs Masking error on real captures (first 131072 frames) ===")
    N = 131072
    for cap in ("system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"):
        in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")[:N*4]
        ref_def = oracle.read_f32(oracle.CAPTURES_DIR / cap / "10_LSM.f32")[:N*4]
        ref_nm = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_nomask)

        st_def = Stage10bLSMPdef.from_lsm_params(params)
        pred_def = st_def.process_interleaved(in_cf, in_ch=4, block_size=512)
        st_nm = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_nomask)
        pred_nm = st_nm.process_interleaved(in_cf, in_ch=4, block_size=512)

        c_def = oracle.compare_f32(ref_def, pred_def)
        c_nm  = oracle.compare_f32(ref_nm, pred_nm)
        # Also compare pred_nm vs ref_def (to see if our masking helped or hurt!)
        c_nm_vs_def = oracle.compare_f32(ref_def, pred_nm)
        print(f"  {cap:25s}: Default SNR={c_def['snr_db']:5.2f} dB | NoMask-vs-NoMask SNR={c_nm['snr_db']:5.2f} dB | PredNoMask-vs-RefDef SNR={c_nm_vs_def['snr_db']:5.2f} dB")

    print("\n=== 2. Check why system_sounds blk 21..25 had g_ref=-8.5 dB vs g_pred=-10.5 dB ===")
    # Check if system_sounds blk 21..25 has Band 0 (ignored) energy or if ref uses a DIFFERENT velocity metric (RMS vs peak, or band-wise)!
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:8192*4]
    ref_sys_ig0 = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                                 overrides=[("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)])
    st_ig0 = Stage10bLSMPdef.from_lsm_params(params, overrides=[("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)])
    pred_ig0 = st_ig0.process_interleaved(in_sys, in_ch=4, block_size=512)
    print("  system_sounds[0..8192] default       :", oracle.fmt_cmp("", oracle.compare_f32(ref_sys, Stage10bLSMPdef.from_lsm_params(params).process_interleaved(in_sys, 4, 512))))
    print("  system_sounds[0..8192] IgnoreLow/Hi=0:", oracle.fmt_cmp("", oracle.compare_f32(ref_sys_ig0, pred_ig0)))

    # Also inspect ch0 output of ref_sys vs pred_sys when IgnoreLow/Hi=0 across blk 10..28!
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    print("\n  blk  |   Default (ref / pred dB)   | IgnoreLow/Hi=0 (ref / pred dB)")
    pred_def8 = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(in_sys, 4, 512)
    for blk in range(10, 28):
        s = blk * 256; e = s + 256
        def rms(buf): return math.sqrt(sum(buf[i*4]**2 for i in range(s, e)) / 256)
        r0 = rms(poff_sys)
        gr_d = 20*math.log10(rms(ref_sys)/r0); gp_d = 20*math.log10(rms(pred_def8)/r0)
        gr_0 = 20*math.log10(rms(ref_sys_ig0)/r0); gp_0 = 20*math.log10(rms(pred_ig0)/r0)
        print(f"  {blk:3d}  |  {gr_d:+6.2f} / {gp_d:+6.2f} ({gp_d-gr_d:+5.2f})  |  {gr_0:+6.2f} / {gp_0:+6.2f} ({gp_0-gr_0:+5.2f})")

if __name__ == "__main__":
    main()
