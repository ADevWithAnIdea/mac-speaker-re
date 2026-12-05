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

    N = 520
    x = array.array("f", [0.0] * (2 * N)); x[0] = 1e-34; x[1] = 1e-34
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-34)

    # Test +-2^40 around lp4 ONLY, around ai48 ONLY, and around BOTH!
    m_hi = array.array("f", [f32(v * math.ldexp(1.0, 40)) for v in mono])
    yl_hi = run_vdsp(lp4, m_hi, 1)
    yl_lo = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in yl_hi])
    up_lo = array.array("f", [yl_lo[i] if i % 6 == 0 else 0.0 for i in range(N)])
    up_hi = array.array("f", [yl_hi[i] if i % 6 == 0 else 0.0 for i in range(N)])

    print("=== Case LR4 230 1e-34 N=520 bs=1 ===")
    print("  +-2^40 around lp4 ONLY :", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai, up_lo, 1))))
    out_both = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in run_vdsp(ai, up_hi, 1)])
    print("  +-2^40 around lp4+ai48 :", oracle.fmt_cmp("", oracle.compare_f32(ora, out_both)))

    # Also test: what if lp4 uses double-precision TDF-II? No, test normal float! Wait: test +-2^40 around lp4 at bs=4 and bs=8!
    for bs in [4, 8]:
        ora_b = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=bs, overrides=ov), 2)[0]
        yl_0 = run_vdsp(lp4, mono, bs)
        up_0 = array.array("f", [yl_0[i] if i % 6 == 0 else 0.0 for i in range(N)])
        yl_h = run_vdsp(lp4, m_hi, bs)
        yl_l = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in yl_h])
        up_l = array.array("f", [yl_l[i] if i % 6 == 0 else 0.0 for i in range(N)])
        out_b_hi = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in run_vdsp(ai, array.array("f", [yl_h[i] if i%6==0 else 0.0 for i in range(N)]), bs)])
        print(f"  bs={bs} current           :", oracle.fmt_cmp("", oracle.compare_f32(ora_b, run_vdsp(ai, up_0, bs))))
        print(f"  bs={bs} +-2^40 lp4 ONLY   :", oracle.fmt_cmp("", oracle.compare_f32(ora_b, run_vdsp(ai, up_l, bs))))
        print(f"  bs={bs} +-2^40 lp4+ai48   :", oracle.fmt_cmp("", oracle.compare_f32(ora_b, out_b_hi)))

    # Print ai48 magnitudes at fr=305..310 for Case 1e-34 (with yl_lo)!
    print("\n=== Case 1e-34 bs=1 with +-2^40 lp4 ONLY: ai48 magnitudes around fr=307 ===")
    cur = up_lo
    for k, s in enumerate(ai):
        cur = run_vdsp([s], cur, 1)
        print(f"  ai[{k}]: {[f'{cur[f]:+.3e}' for f in range(304, 310)]}")
    print(f"  ora  : {[f'{ora[f]:+.3e}' for f in range(304, 310)]}")
    print(f"  diff : {[f'{cur[f]-ora[f]:+.3e}' for f in range(304, 310)]}")


if __name__ == "__main__":
    main()
