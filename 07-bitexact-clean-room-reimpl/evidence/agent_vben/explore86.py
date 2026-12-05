import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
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

    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    caps = {}
    for cap in ("speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
        dd = oracle.CAPTURES_DIR / cap
        xx = oracle.read_f32(dd / "01_Norm.f32")[:96000 * 2]
        oo = oracle.run_box("VirtBass", xx, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        inL, inR = oracle.deinterleave(xx, 2)
        N = len(inL); K = (N + 5) // 6
        xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
        y_lp = run_t3(lib_bq, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        caps[cap] = (N, K, oo, y_8k)

    def eval_cap(cap, H=4000, th=0.90, use_f32=False, h_init=4000, c2_rule="s1_old_gt_s2"):
        N, K, oo, y_8k = caps[cap]
        aa = f32(a_att) if use_f32 else a_att
        ar = f32(a_rel) if use_f32 else a_rel
        thr = f32(th) if use_f32 else th

        def run_det(seq):
            s1 = f32(0.001) if use_f32 else 0.001
            s2 = f32(0.001) if use_f32 else 0.001
            h = h_init
            out = [0.0] * len(seq)
            for k, x in enumerate(seq):
                ax = abs(x)
                s1_old = s1
                if ax > s1:
                    if use_f32:
                        s1 = f32(s1 + f32(aa * f32(ax - s1)))
                        c2 = aa if (s1_old > s2) else ar
                        s2 = f32(s2 + f32(c2 * f32(s1 - s2)))
                    else:
                        s1 += aa * (ax - s1)
                        c2 = aa if (s1_old > s2) else ar
                        s2 += c2 * (s1 - s2)
                    h = H
                else:
                    if h > 0:
                        if ax > thr * s1: h = H
                        else: h -= 1
                    else:
                        if use_f32: s1 = f32(s1 + f32(ar * f32(ax - s1)))
                        else: s1 += ar * (ax - s1)
                    if use_f32: s2 = f32(s2 + f32(ar * f32(s1 - s2)))
                    else: s2 += ar * (s1 - s2)
                out[k] = s2
            return out

        env_in = run_det(y_8k)
        u_8k = array.array("f", [0.0] * K)
        for k in range(K):
            ux = f32(y_8k[k] / max(env_in[k], 0.05))
            if ux > 1.2: ux = 1.2
            elif ux < -1.2: ux = -1.2
            u_8k[k] = f32(3.8 * math.tanh(0.8 * ux))

        s_pre = run_t3(lib_bq, hp_8k + hp_8k + lp_8k, u_8k, 85)
        s_pre_d = array.array("f", [0.0] + [f32(-v) for v in s_pre[:-1]])
        env_out = run_det(s_pre_d)
        s_g = array.array("f", [f32(s_pre_d[k] * (env_in[k] / max(env_out[k], 0.05))) for k in range(K)])
        w2 = run_t3(lib_bq, lp_8k, s_g, 85)
        wet_8k = array.array("f", [0.0] + list(w2[:-1]))
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * wet_8k[k])
        out_m = run_t3(lib_bq, ell_ord, up, 512)
        pred = oracle.interleave([out_m, out_m])
        return oracle.compare_f32(oo, pred)["snr_db"]

    print("=== 1. Sweep H (3998..4003) at th=0.90 ===")
    for H in (3998, 3999, 4000, 4001, 4002):
        r = [f"{c[:6]}:{eval_cap(c, H=H, th=0.90, h_init=H):6.2f}" for c in caps]
        print(f"  H={H}: " + "  |  ".join(r))

    print("\n=== 2. Fine sweep th (0.895..0.906) at H=4001 ===")
    for th in (0.895, 0.898, 0.899, 0.900, 0.901, 0.902, 0.905):
        r = [f"{c[:6]}:{eval_cap(c, H=4001, th=th, h_init=4001):6.2f}" for c in caps]
        print(f"  th={th:.3f}: " + "  |  ".join(r))

    print("\n=== 3. float64 vs float32 envelope arithmetic at H=4001, th=0.90 ===")
    for uf in (False, True):
        r = [f"{c[:6]}:{eval_cap(c, H=4001, th=0.90, use_f32=uf, h_init=4001):6.2f}" for c in caps]
        print(f"  use_f32={str(uf):5s}: " + "  |  ".join(r))


if __name__ == "__main__":
    main()
