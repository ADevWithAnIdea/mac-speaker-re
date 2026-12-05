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


def inspect_case(p3, fc, exp, fr_tgt):
    N = fr_tgt + 10
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 10.0**exp; x[1] = 10.0**exp
    ov = {1: 2.0, 2: fc, 3: float(p3)}
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()]), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = f32(10.0**exp)
    lp = design_butt_lp_f32(fc, (p3+1)//2, 48000.0) * 2
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    print(f"\n=== CASE p3={p3} fc={fc} 1e{exp} around first_fr={fr_tgt} ===")
    cur = mono
    for k, s in enumerate(lp):
        cur = run_vdsp([s], cur, 1)
        print(f"  lp[{k}] : {[f'{cur[f]:+.3e}' for f in range(fr_tgt-3, fr_tgt+2)]}")
    up = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up[i] = cur[i]
    cur2 = up
    for k, s in enumerate(ai):
        cur2 = run_vdsp([s], cur2, 1)
        print(f"  ai[{k}] : {[f'{cur2[f]:+.3e}' for f in range(fr_tgt-3, fr_tgt+2)]}")
    print(f"  ora   : {[f'{ora[f]:+.3e}' for f in range(fr_tgt-3, fr_tgt+2)]}")
    print(f"  mod   : {[f'{cur2[f]:+.3e}' for f in range(fr_tgt-3, fr_tgt+2)]}")
    print(f"  diff  : {[f'{cur2[f]-ora[f]:+.3e}' for f in range(fr_tgt-3, fr_tgt+2)]}")

    # Test power-of-2 shift on BOTH lp AND ai: e.g., what if 6.0f IS multiplied BEFORE ai48?! No, we proved 4608/4608!
    # Wait: what if `2.0f` or `4.0f` or `0.5f` is shifted between lp and ai, OR inside ai?!
    # Test scaling up by 2^e (exact power of 2!) before ai48 and dividing by 2^e on ai[3]!
    def scale_sec(s, sc): return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])
    for e_up in [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8]:
        up_s = array.array("f", [f32(v * math.ldexp(1.0, e_up)) for v in up])
        ai_s = [ai[0], ai[1], ai[2], scale_sec(ai[3], math.ldexp(1.0, -e_up))]
        out = run_vdsp(ai_s, up_s, 1)
        r = oracle.compare_f32(ora, out)
        if r["diffs"] < 10:
            print(f"  *** e_up={e_up:+d} (scale before ai, undo on s0): {oracle.fmt_cmp('', r)}")
    # Also test shifting 2^e between lp sections and ai[0]!
    for e0 in range(-6, 7):
        ai_s = [scale_sec(ai[0], math.ldexp(1.0, e0)), ai[1], ai[2], scale_sec(ai[3], math.ldexp(1.0, -e0))]
        out = run_vdsp(ai_s, up, 1)
        r = oracle.compare_f32(ora, out)
        if r["diffs"] < 10:
            print(f"  *** ai[0]*2^{e0:+d}, ai[3]*2^{-e0:+d}: {oracle.fmt_cmp('', r)}")


def main():
    inspect_case(4, 230.0, -34, 199)
    inspect_case(4, 230.0, -32, 499)
    inspect_case(8, 230.0, -30, 1097)


if __name__ == "__main__":
    main()
