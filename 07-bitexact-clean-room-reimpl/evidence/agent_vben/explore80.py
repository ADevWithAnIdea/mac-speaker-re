import array
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm
from explore33 import butt_lp_exact
from explore36 import butt_sos_bg
from explore73 import lib_bq, f32
from explore76 import run_mon3_custom


def main():
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    # 1. Inspect speech y_8k around k = 3800..5200 (500ms before t = 1.00..1.15s!)
    d = oracle.CAPTURES_DIR / "speech_v100_Poff"
    x_sp = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
    inL, inR = oracle.deinterleave(x_sp, 2)
    N = len(inL); K = (N + 5) // 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    y_lp = run_bqm(lib_bq, butt_lp_exact(119.65323638916016, 4) * 2, xm, 512)
    y_8k = [y_lp[6 * k] for k in range(K)]

    print("=== 1. Speech y_8k peaks between k=3800 and k=5200 (s1 = 0.03973) ===")
    for k0 in range(3800, 5200, 100):
        mx = max(abs(v) for v in y_8k[k0:k0+100])
        print(f"  k={k0:4d}..{k0+99:4d} (t={k0/8000:.3f}s -> +0.5s={(k0+4000)/8000:.3f}s): max|y|={mx:.5f}  (ratio to 0.03973 = {mx/0.03973:.4f})")

    # 2. Sweep hold-reset hysteresis threshold `th` in `if ax > th * s1: h = H` on ALL 3 real captures + small_imp_0.3!
    print("\n=== 2. Sweep hold-reset threshold `th` (if ax > th * s1: h = H) ===")
    caps = {}
    for cap in ("speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
        dd = oracle.CAPTURES_DIR / cap
        xx = oracle.read_f32(dd / "01_Norm.f32")[:96000 * 2]
        oo = oracle.run_box("VirtBass", xx, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        caps[cap] = (xx, oo)

    for th in (1.0, 0.95, 0.90, 0.89125, 0.85, 0.80, 0.75, 0.7071, 0.60, 0.50):
        def mk_fn(thr):
            def fn(seq):
                s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
                for k, x in enumerate(seq):
                    ax = abs(x)
                    s1_old = s1
                    if ax > s1:
                        s1 += a_att * (ax - s1)
                        c2 = a_att if (s1_old > s2) else a_rel
                        s2 += c2 * (s1 - s2)
                        h = H
                    else:
                        if ax > thr * s1:
                            h = H
                        elif h > 0:
                            h -= 1
                        else:
                            s1 += a_rel * (ax - s1)
                        s2 += a_rel * (s1 - s2)
                    out[k] = s2
                return out
            return fn
        res = []
        for cap in ("speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
            xx, oo = caps[cap]
            pred, _, _, _, _ = run_mon3_custom(xx, mk_fn(th))
            res.append(f"{cap[:6]}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
        print(f"  th={th:.5f}: " + "  |  ".join(res))


if __name__ == "__main__":
    main()
