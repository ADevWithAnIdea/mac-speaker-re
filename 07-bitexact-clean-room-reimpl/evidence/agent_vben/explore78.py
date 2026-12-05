import array
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore76 import run_mon3_custom


def main():
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    # V6: (ax > s1 and s1 > s2 and h > 0) -> a_att, else a_rel (NO downward attack!)
    def v6(seq):
        s1 = 0.001; s2 = 0.001; h = 0; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1)
                c2 = a_att if (h > 0 and s1 > s2) else a_rel
                s2 += c2 * (s1 - s2)
                h = H
            else:
                if h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    # V7: What if `s1` AND `s2` are TWO INDEPENDENT IDENTICAL 1-POLE PEAK-HOLD FILTERS IN SERIES?!
    #     WAIT A SECOND!! STOP EVERYTHING!!
    #     TEST TWO IDENTICAL 1-POLE DETECTORS IN SERIES:
    #       Detector 1 (s1): if ax > s1: s1 += a_att*(ax - s1); h1 = H; else if h1>0: h1--; else s1 += a_rel*(ax - s1)
    #       Detector 2 (s2): if s1 > s2: ... NO, we saw at k=17..90 s2 crept at a_rel!
    #     WAIT: What if `s1` ONLY resets `h` when `ax > s1`, and `c2 = a_att if (ax > s2 and s1_old > s2) else a_rel`?
    def v7(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            s1_old = s1
            if ax > s1:
                s1 += a_att * (ax - s1)
                h = H
            elif h > 0:
                h -= 1
            else:
                s1 += a_rel * (ax - s1)
            c2 = a_att if (ax > s2 and s1_old > s2) else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # V8: What if `s2` uses `a_att` when `(s1_new > s2 and was_s1_gt_s2)`? Wait: test `(ax > s1 and s1_old > s2)`!
    def v8(seq):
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
                if h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    # V9: What if `h` is NOT reset to 4000 when `s1 < ax < s2`, ONLY when `ax > s1`... wait we tested G and it got 22 dB!
    #     So `h` DEFINITELY resets when `ax > s1`!
    #     WAIT: Why did V3 drop to 44 dB at t=1.6..2.0s of music_synth AND 47 dB at t=1.2..1.4s of speech?!
    #     Let's check V6, V7, V8 AND print the EXACT ratio oL / pL at t=1.0..2.0s of music_synth and speech!
    for cap in ("music_synth_v100_Poff", "speech_v100_Poff", "system_sounds_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
        o_m3_1 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        print(f"\n=== {cap} (Mon=3, ALC=1) ===")
        for label, fn in [("V6: h>0 && s1>s2 (h_init=0)", v6), ("V7: ax>s2 && s1_old>s2", v7), ("V8: ax>s1 && s1_old>s2", v8)]:
            pred, y8, sp, ei, eo = run_mon3_custom(x, fn)
            c = oracle.compare_f32(o_m3_1, pred)
            print(f"  {label:30s}: SNR = {c['snr_db']:7.2f} dB, max_abs = {c['max_abs']:.3e}")
            if label.startswith("V6") and cap != "system_sounds_v100_Poff":
                oL = np.array(oracle.deinterleave(o_m3_1, 2)[0], dtype=np.float64)
                pL = np.array(oracle.deinterleave(pred, 2)[0], dtype=np.float64)
                for t in range(10):
                    i0, i1 = t * 9600, (t + 1) * 9600
                    oo = oL[i0:i1]; pp = pL[i0:i1]
                    no = np.sqrt(np.mean(oo**2)); ne = np.sqrt(np.mean((oo - pp)**2))
                    rat = np.sum(oo * pp) / max(np.sum(pp**2), 1e-30)
                    snr = 20 * math.log10(max(no, 1e-30) / max(ne, 1e-30))
                    k_mid = (i0 + 4800) // 6
                    print(f"    t={t*0.2:3.1f}..{(t+1)*0.2:3.1f}s: SNR={snr:6.2f}dB rat(o/p)={rat:.6f} ei={ei[k_mid]:.5f} eo={eo[k_mid]:.5f}")


if __name__ == "__main__":
    main()
