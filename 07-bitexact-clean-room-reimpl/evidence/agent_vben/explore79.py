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
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    def trace_v8(seq):
        s1 = 0.001; s2 = 0.001; h = H
        S1, S2, H_arr = [], [], []
        for x in seq:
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
            S1.append(s1); S2.append(s2); H_arr.append(h)
        return S1, S2, H_arr

    fc = 119.65323638916016; f_hi = 374.98126220703125
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    ell7_ord = [ell7[1], ell7[3], ell7[2], ell7[0]]
    hp_8k = butt_sos_bg(fc, 3, True, 8000.0)
    lp_8k = butt_sos_bg(f_hi, 3, False, 8000.0)

    for cap, t_start, t_end in (("speech_v100_Poff", 0.90, 1.70), ("music_synth_v100_Poff", 1.30, 2.00)):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
        o_m3 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)
        ]), 2)[0], dtype=np.float64)

        inL, inR = oracle.deinterleave(x, 2)
        N = len(inL); K = (N + 5) // 6
        xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
        y_lp = run_bqm(lib_bq, butt_lp_exact(fc, 4) * 2, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]

        s1_i, s2_i, h_i = trace_v8(y_8k)
        u_8k = array.array("f", [0.0] * K)
        for k in range(K):
            ux = f32(y_8k[k] / max(s2_i[k], 0.05))
            if ux > 1.2: ux = 1.2
            elif ux < -1.2: ux = -1.2
            u_8k[k] = f32(3.8 * math.tanh(0.8 * ux))
        s_pre = run_t3(lib_bq, hp_8k + hp_8k + lp_8k, u_8k, 85)
        s_pre_d = array.array("f", [0.0] + [f32(-v) for v in s_pre[:-1]])
        s1_o, s2_o, h_o = trace_v8(s_pre_d)
        s_g = array.array("f", [f32(s_pre_d[k] * (s2_i[k] / max(s2_o[k], 0.05))) for k in range(K)])
        w2 = run_t3(lib_bq, lp_8k, s_g, 85)
        wet_8k = array.array("f", [0.0] + list(w2[:-1]))
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * wet_8k[k])
        p_m3 = np.array(run_t3(lib_bq, ell7_ord, up, 512), dtype=np.float64)

        print(f"\n=== {cap}: 25ms trace from {t_start:.2f}s to {t_end:.2f}s ===")
        t = t_start
        while t < t_end - 1e-6:
            i0 = int(round(t * 48000)); i1 = i0 + 1200
            oo = o_m3[i0:i1]; pp = p_m3[i0:i1]
            rat = np.sum(oo * pp) / max(np.sum(pp**2), 1e-30)
            k = (i0 + 600) // 6
            print(f"  t={t:5.3f}s (k={k:5d}): rat={rat:.6f} | in: s1={s1_i[k]:.5f} s2={s2_i[k]:.5f} h={h_i[k]:4d} | out: s1={s1_o[k]:.5f} s2={s2_o[k]:.5f} h={h_o[k]:4d}")
            t += 0.025


if __name__ == "__main__":
    main()
