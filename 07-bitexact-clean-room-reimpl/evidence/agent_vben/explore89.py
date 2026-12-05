import array
import math
import sys
import time

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass, design_elliptic_ai_f32


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")

    print("=== 0. Verify pure-Python design_elliptic_ai_f32 ===")
    for i, s in enumerate(design_elliptic_ai_f32()):
        print(f"  s{i}: b=[{s[0]:.9e}, {s[1]:.9e}, {s[2]:.9e}] a=[1, {s[3]:.9f}, {s[4]:.9f}]")

    print("\n=== 1. FULL-LENGTH stock AID37 captures (01_Norm -> 02_VirtBass, bs=512) ===")
    for cap in (
        "system_sounds_v100_Poff",
        "speech_v100_Poff",
        "music_synth_v100_Poff",
        "bass_sines_v100_Poff",
        "step_transients_v100_Poff",
        "stepped_pink_v100_Poff",
        "dynamic_probe_v100_Poff",
    ):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")
        y_ref = oracle.read_f32(d / "02_VirtBass.f32")
        st = Stage02VirtBass.from_virtbass_params(params)
        t0 = time.perf_counter()
        pred = st.process_interleaved(x, block_size=512)
        dt = (time.perf_counter() - t0) * 1000.0
        c = oracle.compare_f32(y_ref, pred)
        print(f"  {cap:26s} ({len(x)//2:7d} fr, {dt:5.1f}ms): SNR={c['snr_db']:7.2f} dB  max_abs={c['max_abs']:.3e}  max_ulp={c['max_ulp']}")

    print("\n=== 2. Isolated sub-blocks on system_sounds (first 96000 fr = 2.0s) ===")
    x_ss = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    cases = [
        ("Monitor=0 (Input bypass)",   {1: 0.0}),
        ("Bypass=1 (Param 15)",        {15: 1.0}),
        ("Monitor=2 (Dry LP)",         {1: 2.0}),
        ("Dry HP only (L-R diff)",     None),
        ("Dry Full (p7=-100, ALC=0)",  {1: 1.0, 7: -100.0, 8: 0.0, 0: 0.0}),
        ("Monitor=3 Wet (ALC=0)",      {1: 3.0, 0: 0.0}),
        ("Monitor=3 Wet (ALC=1)",      {1: 3.0, 0: 1.0}),
        ("Monitor=1 Stock Full",       {}),
    ]
    for label, ov in cases:
        if ov is None:
            # L - R isolates Stereo Dry HP + AP 100% cleanly (since mono low/wet cancels identically!)
            ref = oracle.run_box("VirtBass", x_ss, block_size=512)
            st = Stage02VirtBass.from_virtbass_params(params)
            pred = st.process_interleaved(x_ss, block_size=512)
            rL, rR = oracle.deinterleave(ref, 2)
            pL, pR = oracle.deinterleave(pred, 2)
            # Also test pure stereo Dry HP on L-only vs -L on R (mono = 0 EXACTLY!)
            x_anti = array.array("f", [0.0] * len(x_ss))
            for i in range(len(x_ss) // 2):
                x_anti[2 * i] = x_ss[2 * i]
                x_anti[2 * i + 1] = -x_ss[2 * i]
            ref_a = oracle.run_box("VirtBass", x_anti, block_size=512)
            st.reset()
            pred_a = st.process_interleaved(x_anti, block_size=512)
            c = oracle.compare_f32(ref_a, pred_a)
            print(f"  {label:28s}: exact={str(c['exact']):5s}  diffs={c['diffs']:7d}/{c['n']}  max_ulp={c['max_ulp']:6d}  SNR={c['snr_db']:7.2f} dB")
        else:
            ov_list = [("VirtBass", pid, val) for pid, val in ov.items()]
            ref = oracle.run_box("VirtBass", x_ss, block_size=512, overrides=ov_list if ov_list else None)
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov if ov else None)
            pred = st.process_interleaved(x_ss, block_size=512)
            c = oracle.compare_f32(ref, pred)
            print(f"  {label:28s}: exact={str(c['exact']):5s}  diffs={c['diffs']:7d}/{c['n']}  max_ulp={c['max_ulp']:6d}  SNR={c['snr_db']:7.2f} dB  max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
