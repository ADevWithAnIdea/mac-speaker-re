import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")

    # 1. Audit ALL diffs on bass_sines_v100_Poff and dynamic_probe_v100_Poff:
    #    What is the LARGEST |ref| among ALL differing samples?!
    for track in ["bass_sines_v100_Poff", "dynamic_probe_v100_Poff"]:
        xin = oracle.read_f32(oracle.CAPTURES_DIR / track / "01_Norm.f32")
        yref = oracle.read_f32(oracle.CAPTURES_DIR / track / "02_VirtBass.f32")
        st = Stage02VirtBass.from_virtbass_params(params)
        ypred = st.process_interleaved(xin, block_size=512)
        max_ref_on_diff = 0.0
        max_abs_diff = 0.0
        n_diff = 0
        n_diff_above_1e25 = 0
        for a, b in zip(yref, ypred):
            if a != b:
                n_diff += 1
                if abs(a) > max_ref_on_diff: max_ref_on_diff = abs(a)
                if abs(a - b) > max_abs_diff: max_abs_diff = abs(a - b)
                if abs(a) > 1e-25: n_diff_above_1e25 += 1
        print(f"  {track:26s}: diffs={n_diff}/{len(yref)} | max|ref| on any diff = {max_ref_on_diff:.3e} | max|diff| = {max_abs_diff:.3e} | diffs with |ref|>1e-25 = {n_diff_above_1e25}")

    # 2. Check p3=2 (LR2 LP) on x[0] = 1e-35 .. 1e-40 at bs=1 and bs=8!
    print("\n=== Check Mon=2 with p3=2 (LR2 LP) on tiny impulses ===")
    N = 128
    for exp in [-33, -35, -37, -38, -39]:
        for bs in [1, 8]:
            x = array.array("f", [0.0] * (2 * N)); x[0] = 10.0**exp; x[1] = 10.0**exp
            ov = {1: 2.0, 2: 230.0, 3: 2.0}
            ora = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass",k,v) for k,v in ov.items()])
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            mod = st.process_interleaved(x, block_size=bs)
            print(f"  p3=2 1e{exp} bs={bs}: {oracle.fmt_cmp('', oracle.compare_f32(ora, mod))}")


if __name__ == "__main__":
    main()
