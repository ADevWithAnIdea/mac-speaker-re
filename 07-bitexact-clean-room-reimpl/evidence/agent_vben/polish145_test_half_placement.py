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


def test_signal(label, x_inter, fc, p3, bs):
    N = len(x_inter) // 2
    ov = [("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, float(p3))]
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x_inter, block_size=bs, overrides=ov), 2)[0]
    lp = design_butt_lp_f32(fc, (p3 + 1) // 2, 48000.0) * 2
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    sum_lr = array.array("f", [f32(x_inter[2*i] + x_inter[2*i+1]) for i in range(N)])
    half_lr = array.array("f", [f32(0.5 * sum_lr[i]) for i in range(N)])

    print(f"\n=== {label} (bs={bs}) ===")
    # 0. Current: 0.5*(L+R) before lp
    yl0 = run_vdsp(lp, half_lr, bs)
    up0 = array.array("f", [yl0[i] if i % 6 == 0 else 0.0 for i in range(N)])
    print("  0. 0.5 before lp48      :", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai, up0, bs))))

    # 1. (L+R) into lp48 -> *0.5 after lp48 (before ai48)
    yl1 = run_vdsp(lp, sum_lr, bs)
    up1 = array.array("f", [f32(0.5 * yl1[i]) if i % 6 == 0 else 0.0 for i in range(N)])
    print("  1. 0.5 after lp48       :", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai, up1, bs))))

    # 2. (L+R) into lp48 -> 0.5 folded into ai[0] (s3)
    up_raw = array.array("f", [yl1[i] if i % 6 == 0 else 0.0 for i in range(N)])
    for k in range(4):
        ai_k = list(ai); ai_k[k] = scale_sec(ai[k], 0.5)
        print(f"  2.{k} 0.5 folded in ai[{k}] :", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai_k, up_raw, bs))))

    # 3. (L+R) into lp48 -> ai48 -> *0.5 after ai48!
    out3 = run_vdsp(ai, up_raw, bs)
    out3h = array.array("f", [f32(0.5 * v) for v in out3])
    print("  3. 0.5 after ai48       :", oracle.fmt_cmp("", oracle.compare_f32(ora, out3h)))

    # 4. Also test 2^k factor (k = +1, +2, +3, -1, -2) around lp+ai (e.g. 6 = 3 * 2, or 0.5 on lp[0])!
    # Wait: what if `mono = 0.5*(L+R)` AND `up[i] = 2.0f * y8[i]` (with `ai[0]` = `3*p0*b0_udc(s3)`!)
    for sc_up in [0.5, 2.0, 4.0, 8.0]:
        up_s = array.array("f", [f32(sc_up * yl0[i]) if i % 6 == 0 else 0.0 for i in range(N)])
        ai_s = [scale_sec(ai[0], 1.0 / sc_up), ai[1], ai[2], ai[3]]
        print(f"  4. up*{sc_up}, ai[0]/{sc_up}   :", oracle.fmt_cmp("", oracle.compare_f32(ora, run_vdsp(ai_s, up_s, bs))))


def main():
    x35 = array.array("f", [0.0] * 80); x35[0] = 1e-35; x35[1] = 1e-35
    test_signal("LR4 230 x[0]=1e-35", x35, 230.0, 4, 1)

    x34 = array.array("f", [0.0] * 1040); x34[0] = 1e-34; x34[1] = 1e-34
    test_signal("LR4 230 x[0]=1e-34", x34, 230.0, 4, 1)

    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    test_signal("bass_sines[:120k] Mon=2", xin, 119.65323638916016, 8, 512)


if __name__ == "__main__":
    main()
