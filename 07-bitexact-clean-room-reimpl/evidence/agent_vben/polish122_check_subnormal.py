import array
import ctypes
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass

def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    for track, idx in [("bass_sines_v100_Poff", 218480), ("dynamic_probe_v100_Poff", 3454670)]:
        xin = oracle.read_f32(oracle.CAPTURES_DIR / track / "01_Norm.f32")
        yref = oracle.read_f32(oracle.CAPTURES_DIR / track / "02_VirtBass.f32")
        st = Stage02VirtBass.from_virtbass_params(params)
        ypred = st.process_interleaved(xin, block_size=512)
        fr = idx // 2
        print(f"\n=== {track} around frame {fr} (sample {idx}) ===")
        for f in range(fr - 3, fr + 6):
            print(f"  fr={f}: in=({xin[2*f]:+.4e},{xin[2*f+1]:+.4e}) ref={yref[2*f]:+.8e} pred={ypred[2*f]:+.8e} diff={ypred[2*f]-yref[2*f]:+.3e}")

        # Also check Monitor=2 vs Dry HP+AP vs Monitor=3 on bass_sines!
        if track == "bass_sines_v100_Poff":
            sub = xin[:240000]
            for label, ov in [("Mon=2", {1:2.0}), ("Mon=3 ALC=0", {0:0.0, 1:3.0}), ("Mon=3 ALC=1", {0:1.0, 1:3.0}), ("Mon=1", {})]:
                ov_l = [("VirtBass", k, v) for k, v in ov.items()]
                r = oracle.run_box("VirtBass", sub, block_size=512, overrides=ov_l)
                s = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
                p = s.process_interleaved(sub, block_size=512)
                print(" ", oracle.fmt_cmp(f"bass_sines[:120k] {label}", oracle.compare_f32(r, p)))

if __name__ == "__main__":
    main()
