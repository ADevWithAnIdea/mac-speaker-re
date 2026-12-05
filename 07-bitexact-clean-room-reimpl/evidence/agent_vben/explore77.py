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


def main():
    sr = 48000
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    # 1. Measure env_out's EXACT hold and release INDEPENDENTLY of env_in!
    #    Use NLD=1, fc=230, p3=4, p5=4, p6=4:
    #    Feed amp=3.0 impulse at n=0 (pk_y=0.0301 -> env_in=0.0301, s_pre peaks at 0.107 > 0.05 -> env_out=0.106!)
    #    Wait: both env_in and env_out peak around k=16 and hold for 500ms!
    #    To decouple env_out from env_in: feed a SECOND impulse of amp=0.5 (pk_y=0.005 < 0.0301!)
    #    Wait: even better! Use a SUSTAINED 20 Hz tone (passes LR_LP, blocked by HP_8k!) so env_in STAYS PINNED AT 0.03,
    #    plus an impulse at t=0 so env_out jumps to 0.10 and then HOLDS and RELEASES while env_in is CONSTANT!
    print("=== 1. Measure env_out HOLD & RELEASE independently (env_in pinned by 20 Hz DC-like tone) ===")
    N1 = int(1.5 * sr)
    s_eo = array.array("f", [0.0] * (N1 * 2))
    # Impulse at n=0 (amp=2.5 -> spikes s_pre to ~0.09 > 0.05) + sustained 20 Hz (amp=0.04 -> pins env_in at 0.04!)
    # + tiny 150 Hz probe (1e-4) so Wet_BP has clean carrier!
    s_eo[0] = 2.5; s_eo[1] = 2.5
    for i in range(N1):
        v = 0.04 * math.sin(2.0 * math.pi * 20.0 * i / sr)
        if i >= 1200:
            v += 1e-4 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_eo[2 * i] += v; s_eo[2 * i + 1] += v
    o0 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_eo, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0], dtype=np.float64)
    o1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_eo, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0], dtype=np.float64)
    # Since env_in is pinned at ~0.04 (constant after 15ms!) and g_in=20, g_tot = 20 * 0.04 / env_out = 0.8 / env_out!
    for t_ms in (50, 100, 200, 300, 400, 480, 500, 520, 600, 800, 1000, 1200, 1400):
        i0 = int(t_ms * 48)
        r = np.sum(o1[i0:i0+960] * o0[i0:i0+960]) / np.sum(o0[i0:i0+960]**2)
        print(f"  t={t_ms:4d}ms: g_tot={r:.7f}  implied_env_out={0.8/r:.7f}")

    # 2. Inspect music_synth around t = 1.0s (where V0 blew up from 87dB to 4.7dB!) AND t = 1.6..2.0s (where V3 dropped to 45dB!)
    print("\n=== 2. Inspect music_synth around t=1.0s and t=1.6..2.0s ===")
    d = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
    x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
    o_m3 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)
    ]), 2)[0], dtype=np.float64)

    fc = 119.65323638916016; f_hi = 374.98126220703125
    inL, inR = oracle.deinterleave(x, 2)
    N = len(inL); K = (N + 5) // 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    y_lp = run_bqm(lib_bq, butt_lp_exact(fc, 4) * 2, xm, 512)
    y_8k = [y_lp[6 * k] for k in range(K)]

    # Run V0 and V3 on y_8k and compare env_in, env_out, h_in, h_o around k=7900..8400 (t=0.99..1.05s) and k=12000..16000!
    def trace_env(seq, mode):
        s1 = 0.001; s2 = 0.001; h = 4000
        S1, S2, H_arr = [], [], []
        for x_ in seq:
            ax = abs(x_)
            if mode == "V0":
                if ax > s1:
                    s1 += a_att * (ax - s1)
                    c2 = a_att if h > 0 else a_rel
                    s2 += c2 * (s1 - s2)
                    h = 4000
                else:
                    if h > 0: h -= 1
                    else: s1 += a_rel * (ax - s1)
                    s2 += a_rel * (s1 - s2)
            elif mode == "V3":
                if ax > s1: s1 += a_att * (ax - s1); h = 4000
                elif h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                c2 = a_att if ax > s2 else a_rel
                s2 += c2 * (s1 - s2)
            S1.append(s1); S2.append(s2); H_arr.append(h)
        return S1, S2, H_arr

    S1_0, S2_0, H_0 = trace_env(y_8k, "V0")
    S1_3, S2_3, H_3 = trace_env(y_8k, "V3")
    print("  Checking where V0 and V3 env_in diverge on music_synth:")
    for k in range(0, K, 400):
        print(f"    k={k:5d} (t={k/8000:.2f}s): max|y|={max(abs(v) for v in y_8k[k:k+400]):.4f} | V0: s1={S1_0[k]:.5f} s2={S2_0[k]:.5f} h={H_0[k]:4d} | V3: s1={S1_3[k]:.5f} s2={S2_3[k]:.5f} h={H_3[k]:4d}")

    # Zoom in on k = 7950..8060 where t = 1.0s note hits!
    print("\n  Zoom k = 7990..8045 (around t=1.0s note):")
    for k in range(7990, 8045):
        if k % 2 == 0 or abs(y_8k[k]) > S1_0[k-1]:
            print(f"    k={k:5d}: |y|={abs(y_8k[k]):.5f} | V0: s1={S1_0[k]:.5f} s2={S2_0[k]:.5f} h={H_0[k]:4d} | V3: s1={S1_3[k]:.5f} s2={S2_3[k]:.5f}")


if __name__ == "__main__":
    main()
