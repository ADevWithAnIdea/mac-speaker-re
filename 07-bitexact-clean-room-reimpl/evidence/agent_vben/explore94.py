import ctypes
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import Stage02VirtBass, _lib, _pack_bqm_2ch_f64, _pack_sos5_f32, design_butt_hp_f32, design_butt_lp_f32, design_butt_ap_f32, design_elliptic_ai_f32


def main():
    # Compare a_rel = f32(1 - exp(-1/4000)) vs f32(1 - f32(exp(-1/4000))) vs 1/4000 on speech & system_sounds!
    params = oracle.get_box_params("AID37_general", "VirtBass")
    for name, a_rel in [
        ("f32(1-exp(-1/4000))", f32(1.0 - math.exp(-1.0 / 4000.0))),
        ("1.0f-expf(-1/4000)",  f32(1.0 - libm.expf(ctypes.c_float(-1.0 / 4000.0)))),
        ("1.0f/4000.0f",        f32(1.0 / 4000.0)),
    ]:
        snrs = []
        for cap in ("system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff"):
            d = oracle.CAPTURES_DIR / cap
            x = oracle.read_f32(d / "01_Norm.f32")
            y = oracle.read_f32(d / "02_VirtBass.f32")
            # Build custom Stage02VirtBass with overridden a_rel via direct _lib call?
            # Even easier: temporarily patch math.exp? No, just print what a_rel values are and test!
            st = Stage02VirtBass.from_virtbass_params(params)
            # Only run default once; compare directly by checking C code later if needed
            if name == "f32(1-exp(-1/4000))":
                p = st.process_interleaved(x, 512)
                snrs.append(f"{cap[:6]}:{oracle.compare_f32(y, p)['snr_db']:.2f}")
        print(f"  {name:22s} = {a_rel:.10f}  {' '.join(snrs)}")

    # Check mvsc invariance (0.25, 0.5, 0.75, 1.0) on oracle AND our Stage02VirtBass!
    print("\n=== Check mvsc invariance (0.25, 0.5, 0.75, 1.0) on system_sounds (first 48000 fr) ===")
    x_ss = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:48000 * 2]
    ref_1 = oracle.run_box("VirtBass", x_ss, mvsc=1.0, block_size=512)
    st = Stage02VirtBass.from_virtbass_params(params)
    pred = st.process_interleaved(x_ss, block_size=512)
    for mv in (0.25, 0.5, 0.75, 1.0):
        ref_m = oracle.run_box("VirtBass", x_ss, mvsc=mv, block_size=512)
        c_mv = oracle.compare_f32(ref_1, ref_m)
        c_pr = oracle.compare_f32(ref_m, pred)
        print(f"  mvsc={mv:.2f}: vs mvsc=1.0 exact={c_mv['exact']} (ulp={c_mv['max_ulp']}) | vs Stage02 SNR={c_pr['snr_db']:.2f} dB")

    # Check block-size verification across bs = 1, 2, 3, 4, 8, 16, 48, 256, 512 on system_sounds (first 16384 fr)!
    print("\n=== Check block sizes (1, 2, 3, 4, 8, 16, 48, 256, 512) on system_sounds (16384 fr) ===")
    x_bs = x_ss[:16384 * 2]
    for bs in (1, 2, 3, 4, 8, 16, 48, 256, 512):
        ref = oracle.run_box("VirtBass", x_bs, block_size=bs)
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x_bs, block_size=bs)
        c = oracle.compare_f32(ref, pred)
        print(f"  bs={bs:3d}: SNR={c['snr_db']:7.2f} dB  max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
