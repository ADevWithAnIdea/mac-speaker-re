import array
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass, design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def main():
    N = 520
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 1e-32; x[1] = 1e-32
    ov = {1: 2.0, 2: 230.0, 3: 4.0}
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()]), 2)[0]
    params = oracle.get_box_params("AID37_general", "VirtBass")
    st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
    mod = oracle.deinterleave(st.process_interleaved(x, block_size=1), 2)[0]

    print("=== LR4 230 x[0]=1e-32 bs=1: (mod - ora) for fr=498..519 ===")
    for f in range(498, 520):
        d = mod[f] - ora[f]
        print(f"  fr={f}: ora={ora[f]:+.8e} mod={mod[f]:+.8e} diff={d:+.4e} ({d/1.121e-44:+7.2f} x 8*2^-149)")

    # Compare the EXACT shape of diff[499..519] against 1-sample impulse into s0, s1*s0, s2*s1*s0, s3*s2*s1*s0!
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    imp = array.array("f", [1.0] + [0.0] * 20)
    print("\n=== Impulse responses starting at each section of ai48 (normalized to [0]=1) ===")
    for start in range(4):
        h = run_vdsp(ai[start:], imp, 1)
        h0 = h[0]
        print(f"  from ai[{start}]: {[round(h[k]/h0, 2) for k in range(10)]}")
    dvec = [mod[499+k] - ora[499+k] for k in range(10)]
    print(f"  ACTUAL diff: {[round(dvec[k]/dvec[0], 2) for k in range(10)]}")


if __name__ == "__main__":
    main()
