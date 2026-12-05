import array
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore73 import run_virtbass_stock


def main():
    for cap in ("music_synth_v100_Poff", "speech_v100_Poff", "system_sounds_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
        y_ref = oracle.read_f32(d / "02_VirtBass.f32")[:96000 * 2]

        # Compare isolated Mon=2, Mon=3(ALC=0), Mon=3(ALC=1), and Dry_full(p7=-100)
        o_m2 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 2.0)])
        p_m2 = run_virtbass_stock(x, bs=512, mon=2)
        o_m3_0 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
        p_m3_0 = run_virtbass_stock(x, bs=512, mon=3, alc=0)
        o_m3_1 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        p_m3_1 = run_virtbass_stock(x, bs=512, mon=3, alc=1)

        print(f"\n=== {cap} ===")
        print(f"  Mon=2 (Dry LP) : SNR={oracle.compare_f32(o_m2, p_m2)['snr_db']:7.2f} dB")
        print(f"  Mon=3 (ALC=0)  : SNR={oracle.compare_f32(o_m3_0, p_m3_0)['snr_db']:7.2f} dB")
        print(f"  Mon=3 (ALC=1)  : SNR={oracle.compare_f32(o_m3_1, p_m3_1)['snr_db']:7.2f} dB")

        # Print time-windowed SNR of Mon=3 (ALC=1) every 0.2s (9600 frames)!
        oL = np.array(oracle.deinterleave(o_m3_1, 2)[0], dtype=np.float64)
        pL = np.array(oracle.deinterleave(p_m3_1, 2)[0], dtype=np.float64)
        for t in range(10):
            i0, i1 = t * 9600, (t + 1) * 9600
            oo = oL[i0:i1]; pp = pL[i0:i1]
            no = np.sqrt(np.mean(oo**2))
            np_ = np.sqrt(np.mean(pp**2))
            ne = np.sqrt(np.mean((oo - pp)**2))
            snr = 20 * math.log10(max(no, 1e-30) / max(ne, 1e-30))
            print(f"    t={t*0.2:3.1f}..{(t+1)*0.2:3.1f}s: rms_o={no:.4e} rms_p={np_:.4e} ratio={no/max(np_,1e-30):.4f} SNR={snr:6.2f} dB")


if __name__ == "__main__":
    main()
