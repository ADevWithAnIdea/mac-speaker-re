import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import Stage02VirtBass, design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    print("=== 1. Compare Stage02 vs Oracle on tiny impulses x[0] = 2^-70 .. 2^-115 (Mon=2, fc=230, p3=4, bs=1 and bs=8) ===")
    for bs in [1, 8]:
        for exp in [-70, -80, -85, -90, -95, -100, -105, -110, -115]:
            x = array.array("f", [0.0] * 64)
            x[0] = math.ldexp(1.0, exp); x[1] = x[0]
            ov = {1: 2.0, 2: 230.0, 3: 4.0}
            ora = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass", k, v) for k, v in ov.items()])
            st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
            mod = st.process_interleaved(x, block_size=bs)
            r = oracle.compare_f32(ora, mod)
            if not r["exact"]:
                print(f"  bs={bs} exp={exp}: {oracle.fmt_cmp('', r)}")
            else:
                print(f"  bs={bs} exp={exp}: BYTE-EXACT (0/64)")

    print("\n=== 2. Check bass_sines[:120k] Mon=2 at bs=1 vs bs=4 vs bs=8 vs bs=512 ===")
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    for bs in [1, 4, 8, 512]:
        ora = oracle.run_box("VirtBass", xin, block_size=bs, overrides=[("VirtBass", 1, 2.0)])
        st = Stage02VirtBass.from_virtbass_params(params, overrides={1: 2.0})
        mod = st.process_interleaved(xin, block_size=bs)
        print(f"  bass_sines[:120k] Mon=2 bs={bs:3d}: {oracle.fmt_cmp('', oracle.compare_f32(ora, mod))}")


if __name__ == "__main__":
    main()
