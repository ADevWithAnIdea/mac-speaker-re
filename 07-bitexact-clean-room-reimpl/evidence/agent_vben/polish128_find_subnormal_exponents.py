import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def main():
    N = 100
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 1e-32; x[1] = 1e-32
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass", 1, 2.0)]), 2)[0]

    mono = array.array("f", [0.0] * N); mono[0] = 1e-32
    lp48 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    # Check intermediate values of lp48 and ai48 around frame 82!
    cur = mono
    for k, s in enumerate(lp48):
        cur = run_vdsp([s], cur, 1)
        print(f"  lp48 sec {k}: fr78..83 = {[f'{cur[i]:+.3e}' for i in range(78, 84)]}")
    up = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up[i] = cur[i]
    cur2 = up
    for k, s in enumerate(ai48):
        cur2 = run_vdsp([s], cur2, 1)
        print(f"  ai48 sec {k} (b0={s[0]:.4f}): fr78..83 = {[f'{cur2[i]:+.3e}' for i in range(78, 84)]}")

    # Test ALL power-of-2 shifts (e3, e2, e1, e0) in [-8..+8] for ai48 on this 100-sample signal!
    print("\n=== Exhaustive ai48 power-of-2 shift search on LR8 119.653 x[0]=1e-32 (bs=1) ===")
    def scale_sec(s, sc): return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])
    best = (999999, None)
    for e3 in range(-6, 7):
        for e2 in range(-6, 7):
            for e1 in range(-6, 7):
                e0 = -(e3 + e2 + e1)
                if abs(e0) > 10: continue
                sos_t = [
                    scale_sec(ai48[0], math.ldexp(1.0, e3)),
                    scale_sec(ai48[1], math.ldexp(1.0, e2)),
                    scale_sec(ai48[2], math.ldexp(1.0, e1)),
                    scale_sec(ai48[3], math.ldexp(1.0, e0)),
                ]
                out = run_vdsp(sos_t, up, 1)
                r = oracle.compare_f32(ora, out)
                if r["diffs"] < best[0]:
                    best = (r["diffs"], (e3, e2, e1, e0), [s[0] for s in sos_t], r)
                    if r["diffs"] == 0:
                        print(f"  *** EXACT 0/100 HIT!! e=({e3:+d},{e2:+d},{e1:+d},{e0:+d}) b0={[f'{v:.8f}' for v in best[2]]}")
    print(f"  Best ai48 shift: diffs={best[0]}/100, e={best[1]}, b0={[f'{v:.8f}' for v in best[2]]}")

    # ALSO TEST: power-of-2 shifts in lp48 (e.g. b0=1 on 3 sections and b0^4 on 1 section? No, b0_lp is not pow2!)
    # Wait: what if we test 2^-k scaling of lp48 sections (power of 2) OR check if up[78] already hit subnormal?!
    print("\n=== Check if lp48 sec 0..3 with power-of-2 shifts fixes fr=82! ===")
    for e0 in [-16, -8, 0, 8, 16]:
        for e1 in [-16, -8, 0, 8, 16]:
            for e2 in [-16, -8, 0, 8, 16]:
                e3 = -(e0 + e1 + e2)
                lpt = [
                    scale_sec(lp48[0], math.ldexp(1.0, e0)),
                    scale_sec(lp48[1], math.ldexp(1.0, e1)),
                    scale_sec(lp48[2], math.ldexp(1.0, e2)),
                    scale_sec(lp48[3], math.ldexp(1.0, e3)),
                ]
                yl = run_vdsp(lpt, mono, 1)
                up2 = array.array("f", [0.0] * N)
                for i in range(0, N, 6): up2[i] = yl[i]
                out = run_vdsp(ai48, up2, 1)
                r = oracle.compare_f32(ora, out)
                if r["diffs"] < 15:
                    print(f"  lp48 e=({e0:+d},{e1:+d},{e2:+d},{e3:+d}): {oracle.fmt_cmp('', r)}")


if __name__ == "__main__":
    main()
