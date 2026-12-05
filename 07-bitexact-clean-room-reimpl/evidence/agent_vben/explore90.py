import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    for cap in ("bass_sines_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")
        y_ref = oracle.read_f32(d / "02_VirtBass.f32")
        st = Stage02VirtBass.from_virtbass_params(params)
        pred = st.process_interleaved(x, block_size=512)

        # Find worst 0.5-second window and worst sample!
        n_fr = len(x) // 2
        best_e = 0.0; best_i = 0
        for i in range(0, len(y_ref), 2):
            e = abs(y_ref[i] - pred[i])
            if e > best_e:
                best_e = e; best_i = i // 2
        print(f"\n=== {cap}: worst_err={best_e:.4e} at frame={best_i} (t={best_i/48000:.3f}s) ===")
        # Windowed SNR every 1.0s
        step = 48000
        for f0 in range(0, n_fr, step):
            f1 = min(f0 + step, n_fr)
            c = oracle.compare_f32(y_ref[2*f0:2*f1], pred[2*f0:2*f1])
            if c["snr_db"] < 110.0:
                print(f"  t={f0/48000:4.1f}..{f1/48000:4.1f}s: SNR={c['snr_db']:6.2f} dB  max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
