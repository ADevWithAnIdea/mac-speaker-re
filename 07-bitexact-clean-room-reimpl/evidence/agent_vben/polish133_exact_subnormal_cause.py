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

    # 1. Check Dry HP+AP (anti-phase) on x[0] = 1e-32, 1e-35, 1e-38 for N=4096 at bs=1 and bs=8!
    print("=== 1. Dry HP+AP (anti-phase) on tiny impulses N=2048 ===")
    N = 2048
    for bs in [1, 8]:
        for p in [-32, -35, -38]:
            x = array.array("f", [0.0] * (2 * N))
            x[0] = 10.0**p; x[1] = -10.0**p
            ora = oracle.run_box("VirtBass", x, block_size=bs)
            st = Stage02VirtBass.from_virtbass_params(params)
            mod = st.process_interleaved(x, block_size=bs)
            r = oracle.compare_f32(ora, mod)
            print(f"  Dry HP+AP bs={bs} x[0]=1e{p}: {oracle.fmt_cmp('', r)}")

    # 2. Check Monitor=2 with p3=2 (oh3=1, 1st-order LR2 LP!) vs p3=4 (LR4) vs p3=8 (LR8) on x[0]=1e-32!
    # Wait: with p3=2 (LR2 LP), b0_lp = 0.015 (100x bigger than LR4's 2e-4!), so lp is 10000x LARGER while ai48 is still tested!
    print("\n=== 2. Isolate lp48 vs ai48: vary fc & p3 so lp48 is NORMAL while ai48 is SUBNORMAL! ===")
    for p3, fc, exp in [(4, 230.0, -32), (4, 230.0, -34), (4, 60.0, -30), (4, 60.0, -29), (8, 230.0, -30)]:
        x = array.array("f", [0.0] * (2 * N))
        x[0] = 10.0**exp; x[1] = 10.0**exp
        ov = {1: 2.0, 2: fc, 3: float(p3)}
        ora = oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()])
        st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        mod = st.process_interleaved(x, block_size=1)
        r = oracle.compare_f32(ora, mod)
        # Also compute lp48 max and ai48 value at first_diff!
        if not r["exact"]:
            fr = r["first_diff"][0] // 2
            lp = design_butt_lp_f32(fc, (p3+1)//2, 48000.0) * 2
            mono = array.array("f", [0.0] * N); mono[0] = f32(10.0**exp)
            yl = run_vdsp(lp, mono, 1)
            print(f"  p3={p3} fc={fc:5.1f} 1e{exp}: first_fr={fr:4d} ora={r['first_diff'][1]:+.3e} | lp[fr]={yl[fr]:+.3e} | lp_s0[fr]={run_vdsp([lp[0]],mono,1)[fr]:+.3e}")
        else:
            print(f"  p3={p3} fc={fc:5.1f} 1e{exp}: BYTE-EXACT (0/{2*N})")

    # 3. WAIT A SECOND!! Check what happens in `vDSP_biquadm` vs `Stage02VirtBass` when we run `bass_sines`
    #    on `Monitor = 1` with `p7 = -100 dB` (Dry Full) vs `Monitor = 2`!
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    for label, ov in [("Dry Full (p7=-100, ALC=0)", {0:0.0, 1:1.0, 7:-100.0})]:
        ora = oracle.run_box("VirtBass", xin, block_size=512, overrides=[("VirtBass",k,v) for k,v in ov.items()])
        st = Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        mod = st.process_interleaved(xin, block_size=512)
        print(f"\n  bass_sines[:120k] {label}: {oracle.fmt_cmp('', oracle.compare_f32(ora, mod))}")


if __name__ == "__main__":
    main()
