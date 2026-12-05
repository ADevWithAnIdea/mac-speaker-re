import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def scale_sec(s, sc): return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])


def main():
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]

    # Test x[0] = 1e-36, 1e-37, 1e-38 at bs=1 to measure EXACT K of lp[0]!
    N = 120
    for exp in [-35, -36, -37]:
        x = array.array("f", [0.0] * (2 * N)); x[0] = 10.0**exp; x[1] = 10.0**exp
        ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
        mono = array.array("f", [0.0] * N); mono[0] = f32(10.0**exp)
        print(f"\n=== LR4 230 x[0]=1e{exp} N={N} bs=1: find EXACT K of lp[0]! ===")
        for k in [0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 20]:
            lp_s = [scale_sec(lp4[0], math.ldexp(1.0, k)), scale_sec(lp4[1], math.ldexp(1.0, -k))]
            yl = run_vdsp(lp_s, mono, 1)
            up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])
            r = oracle.compare_f32(ora, run_vdsp(ai, up, 1))
            print(f"  K={k:2d}: {oracle.fmt_cmp('', r)}")

    # ALSO: inspect fr=307 of Case 1e-34 (with lp_k=+12) to see WHICH section causes fr=307!
    N2 = 320
    x = array.array("f", [0.0] * (2 * N2)); x[0] = 1e-34; x[1] = 1e-34
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
    mono = array.array("f", [0.0] * N2); mono[0] = f32(1e-34)
    lp_12 = [scale_sec(lp4[0], math.ldexp(1.0, 12)), scale_sec(lp4[1], math.ldexp(1.0, -12))]
    y0 = run_vdsp([lp_12[0]], mono, 1)
    y1 = run_vdsp(lp_12, mono, 1)
    up = array.array("f", [y1[i] if i % 6 == 0 else 0.0 for i in range(N2)])
    cur = up
    print("\n=== Case 1e-34 with lp_k=+12 around fr=307 ===")
    print(f"  lp12[0]: {[f'{y0[f]:+.3e}' for f in range(304, 310)]}")
    print(f"  lp12[1]: {[f'{y1[f]:+.3e}' for f in range(304, 310)]}")
    for idx, s in enumerate(ai):
        cur = run_vdsp([s], cur, 1)
        print(f"  ai[{idx}]  : {[f'{cur[f]:+.3e}' for f in range(304, 310)]}")
    print(f"  ora    : {[f'{ora[f]:+.3e}' for f in range(304, 310)]}")
    print(f"  diff   : {[f'{cur[f]-ora[f]:+.3e}' for f in range(304, 310)]}")


if __name__ == "__main__":
    main()
