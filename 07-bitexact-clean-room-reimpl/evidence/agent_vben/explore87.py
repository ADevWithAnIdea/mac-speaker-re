import array
import math
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3, run_bqm
from explore33 import butt_lp_exact
from explore36 import butt_sos_bg
from explore73 import lib_bq, f32


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    ell_secs = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    ell_ord = [ell_secs[3], ell_secs[2], ell_secs[1], ell_secs[0]]
    lp4 = butt_lp_exact(fc, 4) * 2
    hp_8k = butt_sos_bg(fc, 3, True, 8000.0)
    lp_8k = butt_sos_bg(f_hi, 3, False, 8000.0)

    d = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
    x = oracle.read_f32(d / "01_Norm.f32")[:48000 * 2]
    inL, inR = oracle.deinterleave(x, 2)
    N = len(inL); K = (N + 5) // 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    y_lp = run_t3(lib_bq, lp4, xm, 512)
    y_8k = [y_lp[6 * k] for k in range(K)]

    print("=== 1. Diagnose music_synth ALC=0 (NLD=1 vs NLD=3, bs=1 vs bs=512) ===")
    for nld in (1.0, 3.0):
        for bs in (1, 512):
            o = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=bs, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, nld)
            ]), 2)[0]
            y_lp_b = run_t3(lib_bq, lp4, xm, bs)
            y8 = [y_lp_b[6 * k] for k in range(K)]
            if nld == 1.0:
                u8 = array.array("f", [abs(v) for v in y8])
            else:
                u8 = array.array("f", [f32(3.8 * math.tanh(0.8 * v)) for v in y8])
            w0_t3 = run_t3(lib_bq, hp_8k + hp_8k + lp_8k + lp_8k, u8, 1 if bs == 1 else 85)
            w0_bq = run_bqm(lib_bq, hp_8k + hp_8k + lp_8k + lp_8k, u8, 1 if bs == 1 else 85)
            for eng_name, w0 in (("t3", w0_t3), ("bqm", w0_bq)):
                w = array.array("f", [0.0, 0.0] + [f32(-v) for v in w0[:-2]])
                up = array.array("f", [0.0] * N)
                for k in range(K): up[6 * k] = f32(6.0 * w[k])
                pred = run_t3(lib_bq, ell_ord, up, bs)
                c = oracle.compare_f32(o, pred)
                print(f"  NLD={int(nld)} bs={bs:3d} {eng_name}: SNR={c['snr_db']:7.2f} dB, max_abs={c['max_abs']:.3e}")

    # 2. Check Wet_BP block-size behavior on oracle (bs=1, 2, 4, 6, 12, 24, 48, 512) for Mon=3, ALC=0, NLD=3!
    print("\n=== 2. Oracle Mon=3 ALC=0 block-size signature (N=2048) ===")
    x_s = x[:2048 * 2]
    o_s = {}
    for bs in (1, 2, 4, 6, 8, 12, 24, 48, 96, 512):
        o_s[bs] = oracle.deinterleave(oracle.run_box("VirtBass", x_s, block_size=bs, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
    for bs in (1, 2, 4, 6, 8, 12, 24, 48, 96):
        c1 = oracle.compare_f32(o_s[1], o_s[bs])
        c512 = oracle.compare_f32(o_s[512], o_s[bs])
        print(f"  bs={bs:3d}: vs bs=1 exact={str(c1['exact']):5s} ulp={c1['max_ulp']:6d} | vs bs=512 exact={str(c512['exact']):5s} ulp={c512['max_ulp']:6d}")


if __name__ == "__main__":
    main()
