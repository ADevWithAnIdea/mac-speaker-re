import array
import ctypes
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
    params = oracle.get_box_params("AID37_general", "VirtBass")
    # 1. Check Case 1 (p3=4, fc=230, x[0]=1e-34, N=220, bs=1) with ALL ai48 exponent shifts printed!
    N = 220
    x = array.array("f", [0.0] * (2 * N)); x[0] = 1e-34; x[1] = 1e-34
    ov = {1: 2.0, 2: 230.0, 3: 4.0}
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()]), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-34)
    lp = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    yl = run_vdsp(lp, mono, 1)
    up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])

    def scale_sec(s, sc): return (f32(s[0]*sc), f32(s[1]*sc), f32(s[2]*sc), s[3], s[4])
    print("=== 1. Case 1 (p3=4, fc=230, 1e-34, bs=1) ai48 exponent shifts ===")
    for e0 in range(-6, 7):
        ai_s = [scale_sec(ai[0], math.ldexp(1.0, e0)), ai[1], ai[2], scale_sec(ai[3], math.ldexp(1.0, -e0))]
        r = oracle.compare_f32(ora, run_vdsp(ai_s, up, 1))
        print(f"  e3={e0:+2d}, e0={-e0:+2d}: {oracle.fmt_cmp('', r)}")

    # 2. Check if scaling ALL of ai48 (i.e. up * 2^k before ai48, undo on s0) changes anything!
    print("\n=== 2. Case 1: scale up by 2^k before ai48, undo on s0 ===")
    for k in [-4, -2, -1, 0, 1, 2, 4]:
        up_s = array.array("f", [f32(v * math.ldexp(1.0, k)) for v in up])
        ai_s = [ai[0], ai[1], ai[2], scale_sec(ai[3], math.ldexp(1.0, -k))]
        r = oracle.compare_f32(ora, run_vdsp(ai_s, up_s, 1))
        print(f"  k={k:+2d}: {oracle.fmt_cmp('', r)}")

    # 3. Check if scaling lp[0] by 2^k, undo on lp[1] changes Case 1!
    print("\n=== 3. Case 1: scale lp[0] by 2^k, undo on lp[1] ===")
    for k in [-12, -8, -4, -2, 0, 2, 4, 8, 12, 16]:
        lp_s = [scale_sec(lp[0], math.ldexp(1.0, k)), scale_sec(lp[1], math.ldexp(1.0, -k))]
        yl_s = run_vdsp(lp_s, mono, 1)
        up_s = array.array("f", [yl_s[i] if i % 6 == 0 else 0.0 for i in range(N)])
        r = oracle.compare_f32(ora, run_vdsp(ai, up_s, 1))
        print(f"  lp_k={k:+3d}: {oracle.fmt_cmp('', r)}")

    # 4. CHECK Monitor=3 ALC=0 NLD=0 EVEN (p5=4, p6=4) on x[0] = 1e-34, 1e-32, 1e-30!
    print("\n=== 4. Monitor=3 ALC=0 NLD=0 EVEN (p5=4,p6=4) on tiny impulses (bs=1) ===")
    for exp in [-28, -30, -32, -34]:
        xt = array.array("f", [0.0] * 1024); xt[0] = 10.0**exp; xt[1] = 10.0**exp
        ov3 = {0: 0.0, 1: 3.0, 2: 230.0, 3: 4.0, 5: 4.0, 6: 4.0, 9: 0.0}
        o3 = oracle.run_box("VirtBass", xt, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov3.items()])
        s3 = Stage02VirtBass.from_virtbass_params(params, overrides=ov3)
        m3 = s3.process_interleaved(xt, block_size=1)
        print(f"  Mon=3 1e{exp}: {oracle.fmt_cmp('', oracle.compare_f32(o3, m3))}")

    # 5. WAIT A SECOND!! Check vDSP_biquad (NOT biquadm!) vs vDSP_biquadm(C=1) at bs=1 on Case 1!
    # Does vDSP_biquad use DF-II or TDF-II? No, just check if C=1 vDSP_biquadm with double coeffs vs float coeffs differs at bs=1!
    # Wait: in polish131, pure Python TDF-II matched vDSP_biquadm(C=1) to 0/520!
    # WHAT ABOUT C=2 vDSP_biquadm (like Dry HP+AP!) on Case 1?!
    # Let's check with a tiny inline C test? No, first check if libbqm_nch.dylib already exists in SCRATCH!
    print("\n=== 5. Check Case 1 with Monitor=2 at p3=4, fc=230, x[0]=1e-34: what about bs=1 vs bs=2 vs bs=4 vs bs=8? ===")
    for bs in [1, 2, 3, 4, 8]:
        ob = oracle.run_box("VirtBass", x, block_size=bs, overrides=[("VirtBass",k,v) for k,v in ov.items()])
        sb = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        mb = sb.process_interleaved(x, block_size=bs)
        print(f"  bs={bs}: {oracle.fmt_cmp('', oracle.compare_f32(ob, mb))}")


if __name__ == "__main__":
    main()
