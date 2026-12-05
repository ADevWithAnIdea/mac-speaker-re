import array
import math
import struct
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
    # Check LR4 230 x[0] = 1e-32 at bs=1 around fr=499!
    N = 520
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 1e-32; x[1] = 1e-32
    ov = {1: 2.0, 2: 230.0, 3: 4.0}
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()]), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = 1e-32
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    print("=== LR4 230 x[0]=1e-32 bs=1: magnitudes around fr=499 ===")
    cur = mono
    for k, s in enumerate(lp4):
        cur = run_vdsp([s], cur, 1)
        print(f"  lp4  sec {k}: fr496..501 = {[f'{cur[i]:+.3e}' for i in range(496, 502)]}")
    up = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up[i] = cur[i]
    cur2 = up
    for k, s in enumerate(ai48):
        cur2 = run_vdsp([s], cur2, 1)
        print(f"  ai48 sec {k}: fr496..501 = {[f'{cur2[i]:+.3e}' for i in range(496, 502)]}")
    print(f"  ora        : fr496..501 = {[f'{ora[i]:+.3e}' for i in range(496, 502)]}")
    print(f"  mod(vdsp)  : fr496..501 = {[f'{cur2[i]:+.3e}' for i in range(496, 502)]}")

    # WAIT A SECOND!! Check if TDF-II with `z1 = b1*xi - a1*out + z2` vs `fmaf(-a1, out, fmaf(b1, xi, z2))`
    # OR `z2 = fmaf(b2, xi, -a2 * out)` vs `fmaf(-a2, out, b2 * xi)` differs on subnormals!!
    # Check in C? First check: at fr=499, xi=0 for lp4 sec 0! For lp4 sec 0, ALL 3 are identical EXCEPT:
    #   z1 = fmaf(-a1, out, z2)  vs  (-a1 * out) + z2!
    # Wait: run_vdsp IS Apple's native vDSP_biquadm! Does run_vdsp match Stage02VirtBass (VbBiquad) at fr=499?!
    params = oracle.get_box_params("AID37_general", "VirtBass")
    st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
    mod_vb = oracle.deinterleave(st.process_interleaved(x, block_size=1), 2)[0]
    print("\nCompare vDSP_biquadm(C=1) vs VbBiquad on LR4 230 x[0]=1e-32 bs=1:")
    print("  vDSP vs VbBiquad:", oracle.fmt_cmp("", oracle.compare_f32(cur2, mod_vb)))
    print("  vDSP vs Oracle  :", oracle.fmt_cmp("", oracle.compare_f32(ora, cur2)))
    print("  VbBq vs Oracle  :", oracle.fmt_cmp("", oracle.compare_f32(ora, mod_vb)))

    # WAIT A SECOND!! CHECK `x[0] = 1e-38` WITH `Dry HP+AP` (anti-phase!) at bs=1 and bs=8!
    xa = array.array("f", [0.0] * (2 * N))
    xa[0] = 1e-38; xa[1] = -1e-38
    oa = oracle.run_box("VirtBass", xa, block_size=1)
    sa = Stage02VirtBass.from_virtbass_params(params)
    ma = sa.process_interleaved(xa, block_size=1)
    print("\nDry HP+AP anti-phase x[0]=1e-38 bs=1:", oracle.fmt_cmp("", oracle.compare_f32(oa, ma)))

    # CHECK `x[0] = 1e-36` WITH `Monitor=2` at `p3 = 4, fc = 230` — print EXACT lp4 sec 0 z1, z2 at fr=499!
    print("\n=== Check lp4 sec 0 magnitude at fr=0..500 for x[0]=1e-32 ===")
    s0 = lp4[0]
    y0 = run_vdsp([s0], mono, 1)
    for f in [0, 1, 10, 50, 100, 200, 300, 400, 480, 490, 495, 498, 499]:
        print(f"  fr={f:3d}: lp4_s0={y0[f]:+.6e} | lp4_s1={cur[f]:+.6e} | ai_out={cur2[f]:+.6e} | ora={ora[f]:+.6e}")


if __name__ == "__main__":
    main()
