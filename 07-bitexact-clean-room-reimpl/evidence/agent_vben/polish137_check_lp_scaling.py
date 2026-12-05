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
    # 1. Test Case 1 (p3=4, fc=230, 1e-34, N=520, bs=1) AND Case 2 (1e-32, N=520, bs=1) with lp_k = 0..20!
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    for exp in [-34, -32]:
        N = 520
        x = array.array("f", [0.0] * (2 * N)); x[0] = 10.0**exp; x[1] = 10.0**exp
        ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
        ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
        mono = array.array("f", [0.0] * N); mono[0] = f32(10.0**exp)
        print(f"\n=== Case LR4 230 1e{exp} N={N} bs=1: sweep lp_k ===")
        for k in [0, 2, 3, 4, 6, 8, 12, 16, 20]:
            lp_s = [scale_sec(lp4[0], math.ldexp(1.0, k)), scale_sec(lp4[1], math.ldexp(1.0, -k))]
            yl = run_vdsp(lp_s, mono, 1)
            up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])
            r = oracle.compare_f32(ora, run_vdsp(ai, up, 1))
            print(f"  lp_k={k:+2d}: {oracle.fmt_cmp('', r)}")

    # 2. Test on bass_sines[:120k] Mon=2 (bs=512 AND bs=1) with lp48 scaled up by 2^k on early sections, undone on last!
    print("\n=== bass_sines[:120k] Mon=2 (bs=1 and bs=512): test lp48 exponent shift ===")
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    N = len(xin) // 2
    mono = array.array("f", [f32(0.5 * f32(xin[2*i] + xin[2*i+1])) for i in range(N)])
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2

    for bs in [1, 512]:
        ora = oracle.deinterleave(oracle.run_box("VirtBass", xin, block_size=bs, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        for label, es in [
            ("e=(0,0,0,0) [current]", (0, 0, 0, 0)),
            ("e=(+12,+12,+12,-36)",   (12, 12, 12, -36)),
            ("e=(+16,+16,+16,-48)",   (16, 16, 16, -48)),
            ("e=(+20,+20,+20,-60)",   (20, 20, 20, -60)),
            ("e=(+16,0,0,-16)",       (16, 0, 0, -16)),
            ("e=(+16,+16,0,-32)",     (16, 16, 0, -32)),
        ]:
            lp_s = [scale_sec(lp8[i], math.ldexp(1.0, es[i])) for i in range(4)]
            yl = run_vdsp(lp_s, mono, bs)
            up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])
            r = oracle.compare_f32(ora, run_vdsp(ai, up, bs))
            print(f"  bs={bs:3d} {label:24s}: {oracle.fmt_cmp('', r)}")

    # 3. WAIT A SECOND!! What if we ALSO test scaling `mono` UP by 2^+40 before lp8 and undoing 2^-40 on ai[3]?!
    # That tests whether ORACLE NEVER HAS *ANY* SUBNORMALS IN lp8 OR ai48 (i.e. double-precision state or higher internal exponent)!!
    print("\n=== TEST: Scale mono UP by 2^+40 before lp8, undo 2^-40 AFTER ai48 (checks if Oracle has ZERO subnormal rounding inside lp8+ai48!) ===")
    for bs in [1, 512]:
        ora = oracle.deinterleave(oracle.run_box("VirtBass", xin, block_size=bs, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        m_hi = array.array("f", [f32(v * math.ldexp(1.0, 40)) for v in mono])
        yl_hi = run_vdsp(lp8, m_hi, bs)
        up_hi = array.array("f", [yl_hi[i] if i % 6 == 0 else 0.0 for i in range(N)])
        out_hi = run_vdsp(ai, up_hi, bs)
        out_lo = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in out_hi])
        print(f"  bs={bs:3d} scale +-2^40 around lp8+ai48: {oracle.fmt_cmp('', oracle.compare_f32(ora, out_lo))}")
        # Also scale +-2^40 around lp8 ONLY!
        yl_lo = array.array("f", [f32(v * math.ldexp(1.0, -40)) for v in yl_hi])
        up_lo = array.array("f", [yl_lo[i] if i % 6 == 0 else 0.0 for i in range(N)])
        out_lp_only = run_vdsp(ai, up_lo, bs)
        print(f"  bs={bs:3d} scale +-2^40 around lp8 ONLY: {oracle.fmt_cmp('', oracle.compare_f32(ora, out_lp_only))}")


if __name__ == "__main__":
    main()
