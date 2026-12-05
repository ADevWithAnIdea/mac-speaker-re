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
    N = 40
    x = array.array("f", [0.0] * (2 * N)); x[0] = 1e-35; x[1] = 1e-35
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]

    # Check if (2e-35, 0) gives exact same ora as (1e-35, 1e-35)!
    x2 = array.array("f", [0.0] * (2 * N)); x2[0] = f32(2e-35); x2[1] = 0.0
    ora2 = oracle.deinterleave(oracle.run_box("VirtBass", x2, block_size=1, overrides=ov), 2)[0]
    print("Check (1e-35,1e-35) vs (2e-35,0):", oracle.fmt_cmp("", oracle.compare_f32(ora, ora2)))

    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-35)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    # Trace EVERY section for fr = 0..32!
    y_lp0 = run_vdsp([lp4[0]], mono, 1)
    y_lp1 = run_vdsp(lp4, mono, 1)
    up = array.array("f", [y_lp1[i] if i % 6 == 0 else 0.0 for i in range(N)])
    y_ai = []
    cur = up
    for s in ai48:
        cur = run_vdsp([s], cur, 1)
        y_ai.append(cur)

    print("\n=== Trace fr=0..32 for LR4 230 x[0]=1e-35 bs=1 ===")
    for f in range(33):
        u_o = struct.unpack("<I", struct.pack("<f", ora[f]))[0]
        u_m = struct.unpack("<I", struct.pack("<f", y_ai[3][f]))[0]
        mark = f" <-- DIFF ({u_m - u_o:+d}u)!" if u_o != u_m else ""
        print(f"  fr={f:2d}: lp0={y_lp0[f]:+.3e} lp1={y_lp1[f]:+.3e} | ai0={y_ai[0][f]:+.3e} ai1={y_ai[1][f]:+.3e} ai2={y_ai[2][f]:+.3e} | ora={ora[f]:+.6e} ({u_o:#010x}){mark}")

    # WAIT A SECOND!! Check `b0, b1, b2, a1, a2` of lp4 and ai48 in DOUBLE vs FLOAT, AND check `vDSP_biquadm(C=2)`!
    lib_bqm = ctypes.CDLL(str(SCRATCH / "libbqm_nch.dylib"))
    # Check what functions are in libbqm_nch.dylib? Just write a 10-line C check for vDSP_biquadm(C=2) and NEON vs scalar!
    # Wait: first check if `ora` at bs=1, 2, 3, 4, 8 differs at fr=0..32!
    print("\n=== Check bs=1,2,3,4,8 on LR4 230 x[0]=1e-35 N=40 ===")
    params = oracle.get_box_params("AID37_general", "VirtBass")
    for bs in [1, 2, 3, 4, 8]:
        ob = oracle.run_box("VirtBass", x, block_size=bs, overrides=ov)
        sb = Stage02VirtBass.from_virtbass_params(params, overrides={1:2.0, 2:230.0, 3:4.0})
        mb = sb.process_interleaved(x, block_size=bs)
        print(f"  bs={bs}: {oracle.fmt_cmp('', oracle.compare_f32(ob, mb))}")


if __name__ == "__main__":
    main()
