import array
import ctypes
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
from explore73 import butt_hp_48k_exact, butt_ap_exact, lib_bq, f32


def test_env_variant(x_interleaved, o_m3_1, variant_fn, label):
    fc = 119.65323638916016
    f_hi = 374.98126220703125
    oh3, oh5, oh6 = 4, 3, 3
    sr, sr8 = 48000.0, 8000.0
    inL, inR = oracle.deinterleave(x_interleaved, 2)
    N = len(inL); K = (N + 5) // 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    lp4 = butt_lp_exact(fc, oh3) * 2
    y_lp = run_bqm(lib_bq, lp4, xm, 512)
    y_8k = array.array("f", [y_lp[6 * k] for k in range(K)])
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    ell7_ord = [ell7[1], ell7[3], ell7[2], ell7[0]]
    hp_8k = butt_sos_bg(fc, oh6, True, sr8)
    lp_8k = butt_sos_bg(f_hi, oh5, False, sr8)

    env_in = variant_fn(y_8k)
    u_8k = array.array("f", [0.0] * K)
    for k in range(K):
        gin = 1.0 / max(env_in[k], 0.05)
        ux = f32(y_8k[k] * gin)
        if ux > 1.2: ux = 1.2
        elif ux < -1.2: ux = -1.2
        u_8k[k] = f32(3.8 * math.tanh(0.8 * ux))

    s_pre = run_t3(lib_bq, hp_8k + hp_8k + lp_8k, u_8k, 85)
    s_pre_d = array.array("f", [0.0] + [f32(-v) for v in s_pre[:-1]])
    env_out = variant_fn(s_pre_d)
    s_g = array.array("f", [f32(s_pre_d[k] * (env_in[k] / max(env_out[k], 0.05))) for k in range(K)])
    w2 = run_t3(lib_bq, lp_8k, s_g, 85)
    wet_8k = array.array("f", [0.0] + list(w2[:-1]))
    up = array.array("f", [0.0] * N)
    for k in range(K): up[6 * k] = f32(6.0 * wet_8k[k])
    out_m = run_t3(lib_bq, ell7_ord, up, 512)
    pred = oracle.interleave([out_m, out_m])
    c = oracle.compare_f32(o_m3_1, pred)
    print(f"  {label:35s}: SNR = {c['snr_db']:7.2f} dB, max_abs = {c['max_abs']:.3e}")
    return env_in, env_out, s_pre_d, y_8k, out_m


def main():
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    # Define candidate variants of the 2-stage envelope follower!
    # V0: current (c2 = a_att if (ax > s1 and hold > 0) else a_rel)
    def v0(seq):
        s1 = 0.001; s2 = 0.001; h = 0; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1)
                c2 = a_att if h > 0 else a_rel
                s2 += c2 * (s1 - s2)
                h = H
            else:
                if h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    # V1: Stage 1 updates s1; Stage 2 uses a_att if (s1 > s2) AND (ax > s2)? Or (s1 > s2) with NO hold check?
    def v1_s1_gt_s2(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1); h = H
            elif h > 0:
                h -= 1
            else:
                s1 += a_rel * (ax - s1)
            c2 = a_att if s1 > s2 else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # V2: Stage 2 uses c2 from PREVIOUS sample: c2_curr = a_att if prev_s1 > prev_s2 else a_rel!
    def v2_prev_gt(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            c2 = a_att if s1 > s2 else a_rel
            if ax > s1:
                s1 += a_att * (ax - s1); h = H
            elif h > 0:
                h -= 1
            else:
                s1 += a_rel * (ax - s1)
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # V3: Stage 2 uses a_att if (s1_new > s2) AND (h == H) — i.e. ONLY while ax > s1, EXCEPT h starts at H?
    #     Wait: what if h starts at H (4000) AND when ax > s1, c2 = a_att if (ax > s2)?!
    def v3_ax_gt_s2(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1); h = H
            elif h > 0:
                h -= 1
            else:
                s1 += a_rel * (ax - s1)
            c2 = a_att if ax > s2 else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # V4: Stage 1 is (ax > s1 ? a_att : ...); Stage 2 uses a_att if (ax > s1 AND s1_old >= s2) ... no,
    #     WHAT IF `s1` and `s2` are updated with `prev_att` (was attacking on PREVIOUS sample)?
    def v4_prev_att(seq):
        s1 = 0.001; s2 = 0.001; h = H; prev_att = False; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            att = ax > s1
            if att:
                s1 += a_att * (ax - s1); h = H
            elif h > 0:
                h -= 1
            else:
                s1 += a_rel * (ax - s1)
            c2 = a_att if prev_att else a_rel
            s2 += c2 * (s1 - s2)
            prev_att = att
            out[k] = s2
        return out

    # V5: WAIT A SECOND! What if `s2` ALSO has a 1-sample-delayed `c2` that checks `(ax > s1)`? That's v4!
    #     What if `s2` uses `a_att` whenever `ax > s1` AND `s2` is NOT the bug — CHECK `music_synth` at t=1.0s!!
    #     What if `h` is NOT 4000 on `s1`, OR `h` is reset whenever `ax > s2` (NOT `ax > s1`)?!
    def v5_ax_gt_s2_hold(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1)
                c2 = a_att if h > 0 else a_rel
                s2 += c2 * (s1 - s2)
                h = H
            else:
                if h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    for cap in ("music_synth_v100_Poff", "speech_v100_Poff", "system_sounds_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
        o_m3_1 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        print(f"\n=== {cap} (Mon=3, ALC=1) ===")
        test_env_variant(x, o_m3_1, v0, "V0: att && hold>0 (h_init=0)")
        test_env_variant(x, o_m3_1, v5_ax_gt_s2_hold, "V5: att && hold>0 (h_init=4000)")
        test_env_variant(x, o_m3_1, v1_s1_gt_s2, "V1: s1 > s2 (always)")
        test_env_variant(x, o_m3_1, v2_prev_gt, "V2: s1_old > s2_old")
        test_env_variant(x, o_m3_1, v3_ax_gt_s2, "V3: ax > s2")
        test_env_variant(x, o_m3_1, v4_prev_att, "V4: prev_att (1-samp lag)")


if __name__ == "__main__":
    main()
