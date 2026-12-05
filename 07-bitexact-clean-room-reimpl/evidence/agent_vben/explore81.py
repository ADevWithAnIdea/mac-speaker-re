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

    caps = {}
    for cap in ("speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
        dd = oracle.CAPTURES_DIR / cap
        xx = oracle.read_f32(dd / "01_Norm.f32")[:96000 * 2]
        oo = oracle.run_box("VirtBass", xx, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        caps[cap] = (xx, oo)

    # Test 5 clean variations of the 0.9 hold-reset rule!
    def mk_variants(th):
        # M1: ax > th * s1 ALWAYS resets h=H (what we tested in explore80)
        def m1(seq):
            s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x); s1_old = s1
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    s2 += (a_att if s1_old > s2 else a_rel) * (s1 - s2)
                    h = H
                else:
                    if ax > th * s1: h = H
                    elif h > 0: h -= 1
                    else: s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
                out[k] = s2
            return out

        # M2: ONLY when h > 0 does ax > th * s1 reset h = H! (If already releasing, must exceed s1!)
        def m2(seq):
            s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x); s1_old = s1
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    s2 += (a_att if s1_old > s2 else a_rel) * (s1 - s2)
                    h = H
                else:
                    if h > 0:
                        if ax > th * s1: h = H
                        else: h -= 1
                    else:
                        s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
                out[k] = s2
            return out

        # M3: Compare against s2: if ax > th * s2 -> h = H!
        def m3(seq):
            s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x); s1_old = s1
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    s2 += (a_att if s1_old > s2 else a_rel) * (s1 - s2)
                    h = H
                else:
                    if ax > th * s2: h = H
                    elif h > 0: h -= 1
                    else: s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
                out[k] = s2
            return out

        # M4: Compare against s2 AND only when h > 0!
        def m4(seq):
            s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x); s1_old = s1
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    s2 += (a_att if s1_old > s2 else a_rel) * (s1 - s2)
                    h = H
                else:
                    if h > 0:
                        if ax > th * s2: h = H
                        else: h -= 1
                    else:
                        s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
                out[k] = s2
            return out

        # M5: Hold reset ONLY when ax > th * s1, AND when h==0, ax > th * s1 ALSO attacks s1?
        #     No, if ax < s1, attacking s1 would pull s1 DOWN!
        #     Wait: what if `s1` decays slightly during hold? No, we checked s1 was flat!
        #     Wait: what if `h` is ONLY decremented when `ax <= th * s1`, NOT reset to H? (i.e. pause hold!)
        def m5_pause(seq):
            s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x); s1_old = s1
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    s2 += (a_att if s1_old > s2 else a_rel) * (s1 - s2)
                    h = H
                else:
                    if ax > th * s1:
                        pass  # pause!
                    elif h > 0:
                        h -= 1
                    else:
                        s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
                out[k] = s2
            return out

        return [("M1: ax>th*s1->h=H", m1), ("M2: h>0 & ax>th*s1->h=H", m2),
                ("M3: ax>th*s2->h=H", m3), ("M4: h>0 & ax>th*s2->h=H", m4),
                ("M5: ax>th*s1 pauses h", m5_pause)]

    for th in (0.90, 0.91, 0.92):
        print(f"\n=== th = {th:.2f} ===")
        for label, fn in mk_variants(th):
            res = []
            for cap in ("speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
                xx, oo = caps[cap]
                pred, _, _, _, _ = run_mon3_custom(xx, fn)
                res.append(f"{cap[:6]}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
            print(f"  {label:25s}: " + "  |  ".join(res))

    # Inspect speech error under M1(0.90) windowed every 0.2s!
    print("\n=== Speech windowed SNR under M1(0.90) vs M2(0.90) ===")
    xx, oo = caps["speech_v100_Poff"]
    oL = np.array(oracle.deinterleave(oo, 2)[0], dtype=np.float64)
    for label, fn in mk_variants(0.90)[:2]:
        pred, _, _, ei, eo = run_mon3_custom(xx, fn)
        pL = np.array(oracle.deinterleave(pred, 2)[0], dtype=np.float64)
        print(f"  [{label}]")
        for t in range(10):
            i0, i1 = t * 9600, (t + 1) * 9600
            a = oL[i0:i1]; b = pL[i0:i1]
            rat = np.sum(a*b)/max(np.sum(b**2), 1e-30)
            snr = 20*math.log10(max(np.sqrt(np.mean(a**2)),1e-30)/max(np.sqrt(np.mean((a-b)**2)),1e-30))
            print(f"    t={t*0.2:3.1f}..{(t+1)*0.2:3.1f}s: SNR={snr:6.2f}dB rat={rat:.6f}")


if __name__ == "__main__":
    main()
