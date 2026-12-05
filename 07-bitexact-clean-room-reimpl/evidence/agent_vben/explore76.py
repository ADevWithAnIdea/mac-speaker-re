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


def run_mon3_custom(x_interleaved, variant_fn):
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
    return oracle.interleave([out_m, out_m]), y_8k, s_pre_d, env_in, env_out


def main():
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    # Test ALL clean structural variants of the 2-stage peak-hold envelope!
    # A: V3 (ax>s1 for s1&hold; ax>s2 for c2)
    def v_A(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1: s1 += a_att * (ax - s1); h = H
            elif h > 0: h -= 1
            else: s1 += a_rel * (ax - s1)
            c2 = a_att if ax > s2 else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # B: SINGLE branch `if ax > s2` controls s1, s2, AND hold!
    def v_B(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s2:
                s1 += a_att * (ax - s1)
                s2 += a_att * (s1 - s2)
                h = H
            else:
                if h > 0: h -= 1
                else: s1 += a_rel * (ax - s1)
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    # C: `if ax > s1` updates s1 (with a_att); `if ax > s2` updates s2 (with a_att) AND resets hold!
    def v_C(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1: s1 += a_att * (ax - s1)
            elif h == 0: s1 += a_rel * (ax - s1)
            if ax > s2:
                s2 += a_att * (s1 - s2); h = H
            else:
                if h > 0: h -= 1
                s2 += a_rel * (s1 - s2)
            out[k] = s2
        return out

    # D: V3 + FIRST-SAMPLE `s1_old` rule? Wait: what if `s2` updates BEFORE `s1`, or `s1` updates with `ax > s2` and `s2` uses `prev`?!
    #    WAIT A SECOND! Check `s1` updated with `ax > s1` AND `s2` updated BEFORE `s1`? No, check:
    #    What if `s2` is:
    #      if ax > s1: s1 += a_att*(ax - s1); h = H
    #      ...
    #      if ax > s2: s2 += a_att*(s1 - s2)  -> wait WHY did V3 get 99.59 dB on system_sounds and 61.4 dB on music_synth?!
    #    CHECK `s1` release target = 0.0 vs `ax`!
    def v_D_rel0(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1: s1 += a_att * (ax - s1); h = H
            elif h > 0: h -= 1
            else: s1 += a_rel * (0.0 - s1)
            c2 = a_att if ax > s2 else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # E: What if s1 = max(s1, ax) when ax > s1, NO we proved s1 uses a_att=0.918!
    #    What if `s1` is updated with `a_att` if `ax > s1`, and `s2` uses `a_att` if `s1 > s2` AND `h > 0`?!
    def v_E_s1gts2_h(seq):
        s1 = 0.001; s2 = 0.001; h = 0; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1: s1 += a_att * (ax - s1); h = H
            elif h > 0: h -= 1
            else: s1 += a_rel * (ax - s1)
            c2 = a_att if (s1 > s2 and h == H) else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # F: WAIT A SECOND! What if `s2` is UPDATED *FIRST* (from old `s1`), then `s1` is updated?!
    #    Wait: at k=0, if s2 uses old s1 (0.001), s2[0] wouldn't move by 0.0002295*(y0-0.001)!
    #    What if `c2` is chosen BEFORE `s1` is updated, using `ax > s2`? Same as V3!
    #    What if `c2` uses `s1_new > s2_old` ONLY when `ax > s2_old`?
    def v_F_both_gt(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1: s1 += a_att * (ax - s1); h = H
            elif h > 0: h -= 1
            else: s1 += a_rel * (ax - s1)
            c2 = a_att if (ax > s2 and s1 > s2) else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    # G: What if `s1` does NOT reset `hold` when `s1 < ax < s2`, ONLY when `ax > s2` (or `s1_new > s2`)?!
    def v_G(seq):
        s1 = 0.001; s2 = 0.001; h = H; out = [0.0] * len(seq)
        for k, x in enumerate(seq):
            ax = abs(x)
            if ax > s1:
                s1 += a_att * (ax - s1)
                if s1 > s2: h = H
            elif h > 0: h -= 1
            else: s1 += a_rel * (ax - s1)
            c2 = a_att if ax > s2 else a_rel
            s2 += c2 * (s1 - s2)
            out[k] = s2
        return out

    variants = [
        ("A: V3 (ax>s1 for h, ax>s2 for c2)", v_A),
        ("B: single if (ax > s2)", v_B),
        ("C: ax>s1->s1; ax>s2->s2&h", v_C),
        ("D: V3 with rel_to_zero", v_D_rel0),
        ("E: ax>s1->s1&h; (s1>s2 && h==H)->c2", v_E_s1gts2_h),
        ("F: ax>s1->s1&h; (ax>s2 && s1>s2)->c2", v_F_both_gt),
        ("G: ax>s1->s1, s1>s2->h, ax>s2->c2", v_G),
    ]

    for cap in ("music_synth_v100_Poff", "speech_v100_Poff", "system_sounds_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(d / "01_Norm.f32")[:96000 * 2]
        o_m3_1 = oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)])
        print(f"\n=== {cap} (Mon=3, ALC=1) ===")
        for label, fn in variants:
            pred, _, _, _, _ = run_mon3_custom(x, fn)
            c = oracle.compare_f32(o_m3_1, pred)
            print(f"  {label:38s}: SNR = {c['snr_db']:7.2f} dB, max_abs = {c['max_abs']:.3e}")

        # Print time-windowed SNR of best variant (A) on music_synth & speech!
        if cap != "system_sounds_v100_Poff":
            predA, _, _, _, _ = run_mon3_custom(x, v_A)
            oL = np.array(oracle.deinterleave(o_m3_1, 2)[0], dtype=np.float64)
            pL = np.array(oracle.deinterleave(predA, 2)[0], dtype=np.float64)
            print("  [Windowed SNR of A]:")
            for t in range(10):
                i0, i1 = t * 9600, (t + 1) * 9600
                oo = oL[i0:i1]; pp = pL[i0:i1]
                no = np.sqrt(np.mean(oo**2)); ne = np.sqrt(np.mean((oo - pp)**2))
                snr = 20 * math.log10(max(no, 1e-30) / max(ne, 1e-30))
                print(f"    t={t*0.2:3.1f}..{(t+1)*0.2:3.1f}s: rms_o={no:.4e} rms_err={ne:.4e} SNR={snr:6.2f} dB")


if __name__ == "__main__":
    main()
