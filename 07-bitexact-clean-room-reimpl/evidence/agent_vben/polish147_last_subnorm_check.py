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
    # 1. Check Dry HP+AP on 1e-39 .. 1e-43 (bs=1 and bs=8)!
    print("=== 1. Dry HP+AP (anti-phase) on deep subnormals 1e-39 .. 1e-43 ===")
    N = 512
    for exp in [-39, -40, -41, -42, -43]:
        for bs in [1, 8]:
            x = array.array("f", [0.0] * (2 * N))
            x[0] = 10.0**exp; x[1] = -10.0**exp
            o = oracle.run_box("VirtBass", x, block_size=bs)
            s = Stage02VirtBass.from_virtbass_params(params)
            m = s.process_interleaved(x, block_size=bs)
            print(f"  Dry HP+AP 1e{exp} bs={bs}: {oracle.fmt_cmp('', oracle.compare_f32(o, m))}")

    # 2. Check VbBiquad vs vDSP_biquadm(C=1) on bass_sines[:120k] Mon=2 (bs=512)!
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    Nb = len(xin) // 2
    mono = array.array("f", [f32(0.5 * f32(xin[2*i] + xin[2*i+1])) for i in range(Nb)])
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ai = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)
    yl = run_vdsp(lp8, mono, 512)
    up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(Nb)])
    ya_vdsp = run_vdsp(ai, up, 512)
    st = Stage02VirtBass.from_virtbass_params(params, overrides={1: 2.0})
    ya_vb = oracle.deinterleave(st.process_interleaved(xin, block_size=512), 2)[0]
    print("\n=== 2. Compare VbBiquad vs native vDSP_biquadm(C=1) on bass_sines[:120k] Mon=2 ===")
    print("  VbBiquad vs vDSP_biquadm(C=1):", oracle.fmt_cmp("", oracle.compare_f32(ya_vdsp, ya_vb)))

    # 3. WAIT A SECOND!! Check if `x` in `bass_sines` has `L == R` or `L != R`, AND check `vDSP_biquadm` with `FTZ` ONLY on `lp8` vs ONLY on `ai`!
    # Wait: earlier we saw `oracle` does NOT flush `1e-43` to zero!
    # WHAT ABOUT `0.5f * (L + R)` vs `0.5f * L + 0.5f * R` on bass_sines?
    diff_lr = sum(1 for i in range(Nb) if xin[2*i] != xin[2*i+1])
    print(f"  bass_sines[:120k] L!=R count = {diff_lr}/{Nb}")

    # 4. WAIT A SECOND!! Check `s0` (1st-order) using `z1 = fmaf(b1, xi, -a1 * out)` vs `fmaf(-a1, out, b1 * xi)` on 1e-35 N=40 bs=1!
    libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    libm.fmaf.restype = ctypes.c_float
    def fma(a, b, c): return libm.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))

    x35 = array.array("f", [0.0] * 80); x35[0] = 1e-35; x35[1] = 1e-35
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    ora35 = oracle.deinterleave(oracle.run_box("VirtBass", x35, block_size=1, overrides=ov), 2)[0]
    m35 = array.array("f", [0.0] * 40); m35[0] = f32(1e-35)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    yl35 = run_vdsp(lp4, m35, 1)
    up35 = array.array("f", [yl35[i] if i % 6 == 0 else 0.0 for i in range(40)])
    # Run ai[0..2] via vDSP, then ai[3] (s0) with swapped FMA!
    y2 = run_vdsp(ai[:3], up35, 1)
    b0, b1, _, a1, _ = ai[3]
    z1 = 0.0; out_sw = array.array("f", [0.0] * 40)
    for i, xi in enumerate(y2):
        o = fma(b0, xi, z1)
        z1 = fma(b1, xi, f32(-a1 * o))
        out_sw[i] = o
    print("\n=== 4. Test s0 swapped FMA on 1e-35 N=40 bs=1 ===")
    print("  s0 swapped FMA:", oracle.fmt_cmp("", oracle.compare_f32(ora35, out_sw)))


if __name__ == "__main__":
    main()
