import array
import ctypes
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass, design_butt_hp_f32, design_butt_lp_f32, design_butt_ap_f32
from mac_primitives import f32


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    d = oracle.CAPTURES_DIR / "bass_sines_v100_Poff"
    x = oracle.read_f32(d / "01_Norm.f32")
    y_ref = oracle.read_f32(d / "02_VirtBass.f32")

    # Inspect input at t = 14.0..16.0s!
    f0 = 14 * 48000; f1 = 16 * 48000
    x_seg = x[2*f0 : 2*f1]
    mx_in = max(abs(v) for v in x_seg)
    # Estimate frequency via zero crossings of L channel in middle of segment
    zc = 0
    for i in range(48000, 96000):
        if x_seg[2*i - 2] <= 0.0 and x_seg[2*i] > 0.0:
            zc += 1
    print(f"bass_sines t=14..16s: max|in|={mx_in:.4f}, approx freq={zc} Hz")

    # Test isolated steady sine wave matching t=14..16s (e.g. 40, 50, 60, 80, 100 Hz at amp=0.5)
    # on Mon=2, Mon=3(ALC=0), Mon=3(ALC=1), Mon=1!
    print("\n=== Steady loud bass sines (amp=0.5, N=48000 = 1.0s): check Mon=2, Mon=3(ALC=0), Mon=3(ALC=1), Mon=1 ===")
    N = 48000
    for freq in (30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = 0.5 * math.sin(2.0 * math.pi * freq * i / 48000.0)
            s[2*i] = v; s[2*i+1] = v
        snrs = []
        for tag, ov in [("M2", {1: 2.0}), ("M3_0", {1: 3.0, 0: 0.0}), ("M3_1", {1: 3.0, 0: 1.0}), ("M1", {})]:
            ov_l = [("VirtBass", k, v) for k, v in ov.items()] if ov else None
            ref = oracle.run_box("VirtBass", s, block_size=512, overrides=ov_l)
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov if ov else None)
            pred = st.process_interleaved(s, block_size=512)
            c = oracle.compare_f32(ref, pred)
            snrs.append(f"{tag}:{c['snr_db']:6.2f}")
        print(f"  f={freq:5.1f} Hz (amp=0.5): " + " | ".join(snrs))

    # Also check: at f=50 Hz amp=0.5, check bs=1 vs bs=512 on M3_0 and M3_1!
    print("\n=== Check f=50 Hz amp=0.5 at bs=1 vs bs=48 vs bs=512 ===")
    s50 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.5 * math.sin(2.0 * math.pi * 50.0 * i / 48000.0)
        s50[2*i] = v; s50[2*i+1] = v
    for bs in (1, 48, 512):
        for alc in (0.0, 1.0):
            ov = {1: 3.0, 0: alc}
            ref = oracle.run_box("VirtBass", s50, block_size=bs, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, alc)])
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            pred = st.process_interleaved(s50, block_size=bs)
            c = oracle.compare_f32(ref, pred)
            # Also check steady-state ratio (second half!)
            dot = sum(ref[i]*pred[i] for i in range(N, 2*N, 2))
            p2 = sum(pred[i]*pred[i] for i in range(N, 2*N, 2))
            rat = dot / p2 if p2 > 0 else 0
            print(f"  bs={bs:3d} ALC={int(alc)}: SNR={c['snr_db']:6.2f} dB, max_abs={c['max_abs']:.3e}, tail_rat={rat:.8f}")


if __name__ == "__main__":
    main()
