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

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    # Test 1: Check ALL 3 signals with fine sweep of (a1, a2) in:
    #   Model X: s1 = max(s1, ax) [instant peak!], s2 += a2*(s1 - s2) when was_holding else a_rel*(s1 - s2)
    #   Model Y: s1 += a1*(ax - s1) when ax>s1, s2 = s1 when was_holding else s2 += a_rel*(s1 - s2)
    #   Model Z: s1 += a1*(ax - s1) when ax>s1, s2 += a2*(s1 - s2) when was_holding else a_rel*(s1 - s2)
    #   Model W: s1 = max(s1, ax), s2 += a2*(s1 - s2) ALWAYS when s1 > s2 (NO was_holding!) -> wait already tested!
    #   Model U: SINGLE state `env`: on first sample above env (when hold==0), uses a_rel; when hold>0, uses a1!
    tests = []
    N1 = 600
    im1 = array.array("f", [0.0] * (N1 * 2)); im1[0] = 0.3; im1[1] = 0.3
    xm1 = array.array("f", [0.3] + [0.0] * (N1 - 1))
    tests.append(("small_imp_0.3", im1, xm1))

    im2 = array.array("f", [0.0] * (N1 * 2)); im2[0] = 0.3; im2[1] = 0.3; im2[360] = 0.6; im2[361] = 0.6
    xm2 = array.array("f", [0.0] * N1); xm2[0] = 0.3; xm2[180] = 0.6
    tests.append(("double_imp", im2, xm2))

    N3 = 1800
    for freq in (60.0, 150.0):
        s = array.array("f", [0.0] * (N3 * 2))
        xm = array.array("f", [0.0] * N3)
        for i in range(N3):
            v = 0.004 * math.sin(2.0 * math.pi * freq * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
        tests.append((f"sin_{int(freq)}Hz", s, xm))

    # Precompute oracle & y_8k & s_pre
    precomp = []
    for name, sig, xm in tests:
        N = len(xm); K = N // 6
        m1 = run_mon3(sig, 1)
        y_lp = run_bqm(lib, lp4, xm, 512)
        y_8k = [y_lp[6 * k] for k in range(K)]
        v_8k = array.array("f", [abs(x) for x in y_8k])
        s_pre = run_t3(lib, hp1 + hp1 + lp1, v_8k, 512)
        precomp.append((name, N, K, m1, y_8k, s_pre))

    def eval_pred(N, K, m1, s_pre, env):
        s_g = array.array("f", [f32(s_pre[k] * 400.0 * env[k]) for k in range(K)])
        w = run_t3(lib, lp1, s_g, 512)
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * w[k])
        pred = run_t3(lib, ell7, up, 512)
        return oracle.compare_f32(m1, pred)["snr_db"], pred

    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    print("=== Test Model X: s1 = max(s1, |y|) [INSTANT], s2 += c*(s1-s2), c = a2 if prev_hold else a_rel ===")
    for a2 in (0.80, 0.8333333, 0.85, 0.855, 0.86, 0.865, 0.87, 0.88, 0.90):
        snrs = []
        for name, N, K, m1, y_8k, s_pre in precomp:
            s1 = 0.001; s2 = 0.001; hold = 0; env = []
            for x in y_8k:
                ax = abs(x)
                was_h = hold > 0
                if ax > s1: s1 = ax; hold = 4000
                elif hold > 0: hold -= 1
                else: s1 = s1 + a_rel * (ax - s1)
                c = a2 if was_h else a_rel
                s2 = s2 + c * (s1 - s2)
                env.append(s2)
            snr, _ = eval_pred(N, K, m1, s_pre, env)
            snrs.append(f"{name}:{snr:6.2f}")
        print(f"  a2={a2:.6f}: " + "  ".join(snrs))

    print("\n=== Test Model X2: s1 = max(s1, |y|), s2 += c*(s1-s2), c = a2 if prev_att else a_rel ===")
    for a2 in (0.8333333, 0.85, 0.86, 0.865, 0.87, 0.88):
        snrs = []
        for name, N, K, m1, y_8k, s_pre in precomp:
            s1 = 0.001; s2 = 0.001; prev_a = False; env = []
            for x in y_8k:
                ax = abs(x)
                att = ax > s1
                if att: s1 = ax
                c = a2 if prev_a else a_rel
                s2 = s2 + c * (s1 - s2)
                env.append(s2)
                prev_a = att
            snr, _ = eval_pred(N, K, m1, s_pre, env)
            snrs.append(f"{name}:{snr:6.2f}")
        print(f"  a2={a2:.6f}: " + "  ".join(snrs))

    print("\n=== Test Model Y: s1 += a1*(ax-s1) if ax>s1, s2 = s1 if prev_hold else s2+a_rel*(s1-s2) ===")
    for a1 in (0.8333333, 0.84, 0.845, 0.85, 0.855, 0.86, 0.865, 0.87):
        snrs = []
        for name, N, K, m1, y_8k, s_pre in precomp:
            s1 = 0.001; s2 = 0.001; hold = 0; env = []
            for x in y_8k:
                ax = abs(x)
                was_h = hold > 0
                if ax > s1: s1 = s1 + a1 * (ax - s1); hold = 4000
                elif hold > 0: hold -= 1
                else: s1 = s1 + a_rel * (ax - s1)
                s2 = s1 if was_h else (s2 + a_rel * (s1 - s2))
                env.append(s2)
            snr, _ = eval_pred(N, K, m1, s_pre, env)
            snrs.append(f"{name}:{snr:6.2f}")
        print(f"  a1={a1:.6f}: " + "  ".join(snrs))

    print("\n=== Test Model Y2: s1 = max(s1, ax), s2 += a2*(s1-s2) ALWAYS (no hold check, wait why?) -> vs s1 = s1 + a1*(ax-s1) ONLY when prev_hold ===")
    # WAIT: What if s2 is updated with a2 ONLY when s1_prev > s2_prev (or s1_old > s2_old), i.e. s2 uses a_att if s1_prev > s2 else a_rel?!
    for a1, a2 in ((1.0, 0.85), (1.0, 0.8646647), (0.8646647, 1.0), (0.917915, 0.917915), (1.0, 0.8333333)):
        snrs = []
        for name, N, K, m1, y_8k, s_pre in precomp:
            s1 = 0.001; s2 = 0.001; env = []
            for x in y_8k:
                ax = abs(x)
                c2 = a2 if (s1 > s2) else a_rel
                if ax > s1: s1 = s1 + a1 * (ax - s1)
                s2 = s2 + c2 * (s1 - s2)
                env.append(s2)
            snr, _ = eval_pred(N, K, m1, s_pre, env)
            snrs.append(f"{name}:{snr:6.2f}")
        print(f"  (s1_old>s2) a1={a1:.5f},a2={a2:.5f}: " + "  ".join(snrs))


if __name__ == "__main__":
    main()
