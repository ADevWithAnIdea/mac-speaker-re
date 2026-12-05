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
    N = 40
    x = array.array("f", [0.0] * (2 * N)); x[0] = 1e-35; x[1] = 1e-35
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-35)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    yl = run_vdsp(lp4, mono, 1)
    up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])

    print("=== Exhaustive (e3, e2, e1, e0) search on LR4 230 x[0]=1e-35 N=40 bs=1 ===")
    best = []
    for e3 in range(-4, 5):
        for e2 in range(-4, 5):
            for e1 in range(-4, 7):
                e0 = -(e3 + e2 + e1)
                if abs(e0) > 10: continue
                ai_s = [
                    scale_sec(ai[0], math.ldexp(1.0, e3)),
                    scale_sec(ai[1], math.ldexp(1.0, e2)),
                    scale_sec(ai[2], math.ldexp(1.0, e1)),
                    scale_sec(ai[3], math.ldexp(1.0, e0)),
                ]
                r = oracle.compare_f32(ora, run_vdsp(ai_s, up, 1))
                if r["diffs"] <= 12:
                    best.append((r["diffs"], r["max_ulp"], (e3, e2, e1, e0), r))
    best.sort(key=lambda t: (t[0], t[1]))
    for d, mu, e, r in best[:15]:
        print(f"  e={e}: {oracle.fmt_cmp('', r)}")

    # ALSO TEST: what if up[i] = 6.0f * y8[i] is NOT folded into s3? No, we proved 4608/4608!
    # WAIT A SECOND!! WHAT IF `6.0f` IS FOLDED INTO `s3` AS `0.37299564`, AND WHAT IF `H_AI` USES
    # `b2 = b0` vs `b2 = b0`... wait: check `Stage02VirtBass` on `x[0] = 1e-35` WITH `bs = 1`
    # when we replace `lp4` with `double`? Wait: check if `yl` (from lp4) at fr=0..24 had ANY subnormal error!
    yl_hi = run_vdsp(lp4, array.array("f", [f32(v * math.ldexp(1.0, 40)) for v in mono]), 1)
    up_hi_lo = array.array("f", [f32(yl_hi[i] * math.ldexp(1.0, -40)) if i % 6 == 0 else 0.0 for i in range(N)])
    print("\nCompare up (normal lp4) vs up_hi_lo (+-2^40 lp4) at fr=0,6,12,18,24,30:")
    for f in [0, 6, 12, 18, 24, 30]:
        print(f"  fr={f:2d}: up={up[f]:+.8e}  up_hi_lo={up_hi_lo[f]:+.8e}  diff={up[f]-up_hi_lo[f]:+.3e}")
    print("Run ai48 on up_hi_lo vs ora:", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai, up_hi_lo, 1))))

    # ALSO TEST: Run `lp4` with `e_lp = (+k, -k)` AND check `up[0, 6, 12, 18, 24, 30]`!
    for k in [2, 4, 8, 12]:
        lp_s = [scale_sec(lp4[0], math.ldexp(1.0, k)), scale_sec(lp4[1], math.ldexp(1.0, -k))]
        yls = run_vdsp(lp_s, mono, 1)
        ups = array.array("f", [yls[i] if i % 6 == 0 else 0.0 for i in range(N)])
        print(f"  lp_k={k:2d} vs ora: {oracle.fmt_cmp('', oracle.compare_f32(ora, run_vdsp(ai, ups, 1)))}")


if __name__ == "__main__":
    main()
