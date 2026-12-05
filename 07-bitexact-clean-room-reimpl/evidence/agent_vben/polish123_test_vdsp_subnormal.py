import array
import ctypes
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def main():
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    ora = oracle.run_box("VirtBass", xin, block_size=512, overrides=[("VirtBass", 1, 2.0)])
    oraL = oracle.deinterleave(ora, 2)[0]

    # Run Monitor=2 using native vDSP_biquadm (C=1) on both lp48 and ai48!
    N = len(xin) // 2
    mono = array.array("f", [f32(0.5 * f32(xin[2*i] + xin[2*i+1])) for i in range(N)])
    lp48 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    yl = run_vdsp(lp48, mono, 512)
    up = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up[i] = yl[i]
    ai = run_vdsp(ai48, up, 512)
    print("Native vDSP_biquadm(C=1) on bass_sines[:120k] Mon=2:", oracle.fmt_cmp("Mon=2", oracle.compare_f32(oraL, ai)))


if __name__ == "__main__":
    main()
