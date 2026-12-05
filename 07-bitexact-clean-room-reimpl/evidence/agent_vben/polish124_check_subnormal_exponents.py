import array
import math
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
    N = len(xin) // 2
    mono = array.array("f", [f32(0.5 * f32(xin[2*i] + xin[2*i+1])) for i in range(N)])
    lp48 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    # Check intermediate magnitudes of lp48 and ai48 around frame 109172!
    cur = mono
    for k, s in enumerate(lp48):
        cur = run_vdsp([s], cur, 512)
        print(f"  lp48 sec {k}: val[109170..109174] = {[f'{cur[i]:+.3e}' for i in range(109170, 109175)]}")
    up = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up[i] = cur[i]
    cur2 = up
    for k, s in enumerate(ai48):
        cur2 = run_vdsp([s], cur2, 512)
        print(f"  ai48 sec {k} (b0={s[0]:.4f}): val[109170..109174] = {[f'{cur2[i]:+.3e}' for i in range(109170, 109175)]}")

    # Test shifting powers of 2 among ai48 sections (e.g. s3 * 2^e3, s2 * 2^e2, s1 * 2^e1, s0 * 2^(-e3-e2-e1))!
    # Also test: what if s3 has 2^0 (= 1.49198) or 2^-1 (0.74599) or 2^+2 (5.9679), or s2/s1 scaled up by 2^k so they don't hit subnormal?!
    print("\n=== Testing power-of-2 exponent shifts in ai48 on bass_sines[:120k] Mon=2 ===")
    def scale_sec(s, sc):
        return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])

    for e3 in [-2, -1, 0, 1, 2, 3]:
        for e2 in [0, 1, 2, 3, 4]:
            for e1 in [0, 2, 4, 6]:
                e0 = -(e3 + e2 + e1)
                sos_t = [
                    scale_sec(ai48[0], math.ldexp(1.0, e3)),
                    scale_sec(ai48[1], math.ldexp(1.0, e2)),
                    scale_sec(ai48[2], math.ldexp(1.0, e1)),
                    scale_sec(ai48[3], math.ldexp(1.0, e0)),
                ]
                out = run_vdsp(sos_t, up, 512)
                r = oracle.compare_f32(oraL, out)
                if r["diffs"] < 10800:
                    print(f"  e=({e3:+d},{e2:+d},{e1:+d},{e0:+d}): b0={[f'{s[0]:.5f}' for s in sos_t]} -> {oracle.fmt_cmp('', r)}")

    print("\n=== Testing lp48 section orders on bass_sines[:120k] Mon=2 ===")
    sA, sB = design_butt_lp_f32(119.65323638916016, 4, 48000.0)
    for nm, lp_ord in [
        ("[A, B, A, B]", [sA, sB, sA, sB]),
        ("[B, A, B, A]", [sB, sA, sB, sA]),
        ("[A, A, B, B]", [sA, sA, sB, sB]),
        ("[B, B, A, A]", [sB, sB, sA, sA]),
    ]:
        yl = run_vdsp(lp_ord, mono, 512)
        up2 = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up2[i] = yl[i]
        out = run_vdsp(ai48, up2, 512)
        print(f"  lp48 {nm}: {oracle.fmt_cmp('', oracle.compare_f32(oraL, out))}")

    # Also test: what if we feed a tiny subnormal impulse x[0] = 2^-120 into Monitor=2 at bs=1?!
    print("\n=== Direct subnormal probe: Monitor=2 with x[0] = 2^-100, 2^-110, 2^-115, 2^-120 ===")
    for exp in [-80, -90, -100, -105, -110, -115, -120]:
        x = array.array("f", [0.0] * 64)
        x[0] = math.ldexp(1.0, exp); x[1] = x[0]
        oo = oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)])
        print(f"  x[0]=2^{exp}: ora[0..3] = {[f'{oo[2*i]:.4e}' for i in range(4)]}")


if __name__ == "__main__":
    main()
