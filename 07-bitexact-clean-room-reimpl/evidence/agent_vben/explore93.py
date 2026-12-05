import array
import ctypes
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import design_butt_hp_f32, design_butt_lp_f32, design_elliptic_ai_f32, _pack_sos5_f32
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    N = 48000; K = N // 6
    s30 = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.5 * math.sin(2.0 * math.pi * 30.0 * i / 48000.0)
        s30[2*i] = v; s30[2*i+1] = v; xm[i] = v

    # 1. Check LR8_LP(48k) section order on Monitor=2 (bs=48)!
    o_m2 = oracle.deinterleave(oracle.run_box("VirtBass", s30, block_size=48, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    lp_j0, lp_j1 = design_butt_lp_f32(fc, 4, 48000.0)
    ell = design_elliptic_ai_f32()
    print("=== 1. LR8_LP(48k) section order on 30 Hz Monitor=2 (bs=48) ===")
    for name, lp_ord in [
        ("[j0, j1, j0, j1]", [lp_j0, lp_j1, lp_j0, lp_j1]),
        ("[j1, j0, j1, j0]", [lp_j1, lp_j0, lp_j1, lp_j0]),
        ("[j0, j0, j1, j1]", [lp_j0, lp_j0, lp_j1, lp_j1]),
        ("[j1, j1, j0, j0]", [lp_j1, lp_j1, lp_j0, lp_j0]),
    ]:
        yl = run_t3(lib_bq, lp_ord, xm, 48)
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6*k] = f32(6.0 * yl[6*k])
        pred = run_t3(lib_bq, ell, up, 48)
        c = oracle.compare_f32(o_m2, pred)
        print(f"  {name}: SNR={c['snr_db']:7.2f} dB, max_abs={c['max_abs']:.3e}")

    # 2. Check Wet_BP(8k) section order on 30 Hz Monitor=3 ALC=0 (bs=1 and bs=48)!
    o_m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s30, block_size=1, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    o_m3_48 = oracle.deinterleave(oracle.run_box("VirtBass", s30, block_size=48, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    hp2, hp1 = design_butt_hp_f32(fc, 3, 8000.0)
    lp2, lp1 = design_butt_lp_f32(f_hi, 3, 8000.0)

    print("\n=== 2. Wet_BP(8k) section order on 30 Hz Mon=3 ALC=0 (bs=1 & bs=48) ===")
    orders = [
        ("[hp2,hp1,hp2,hp1,lp2,lp1,lp2,lp1]", [hp2, hp1, hp2, hp1, lp2, lp1, lp2, lp1]),
        ("[hp1,hp2,hp1,hp2,lp1,lp2,lp1,lp2]", [hp1, hp2, hp1, hp2, lp1, lp2, lp1, lp2]),
        ("[hp2,hp2,hp1,hp1,lp2,lp2,lp1,lp1]", [hp2, hp2, hp1, hp1, lp2, lp2, lp1, lp1]),
        ("[hp1,hp1,hp2,hp2,lp1,lp1,lp2,lp2]", [hp1, hp1, hp2, hp2, lp1, lp1, lp2, lp2]),
        ("[lp2,lp1,hp2,hp1,hp2,hp1,lp2,lp1]", [lp2, lp1, hp2, hp1, hp2, hp1, lp2, lp1]),
        ("[lp1,lp2,hp1,hp2,hp1,hp2,lp1,lp2]", [lp1, lp2, hp1, hp2, hp1, hp2, lp1, lp2]),
    ]
    for bs, o_ref in ((1, o_m3_1), (48, o_m3_48)):
        yl = run_t3(lib_bq, [lp_j0, lp_j1, lp_j0, lp_j1], xm, bs)
        u8 = array.array("f", [f32(3.8 * math.tanh(0.8 * yl[6*k])) for k in range(K)])
        print(f"  --- bs={bs} ---")
        for name, bp_ord in orders:
            w0 = run_t3(lib_bq, bp_ord, u8, 1 if bs == 1 else 8)
            w = array.array("f", [0.0, 0.0] + [f32(-v) for v in w0[:-2]])
            up = array.array("f", [0.0] * N)
            for k in range(K): up[6*k] = f32(6.0 * w[k])
            pred = run_t3(lib_bq, ell, up, bs)
            c = oracle.compare_f32(o_ref, pred)
            print(f"    {name}: SNR={c['snr_db']:7.2f} dB, max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
