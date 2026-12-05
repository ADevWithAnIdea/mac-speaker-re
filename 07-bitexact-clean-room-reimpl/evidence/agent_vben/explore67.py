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


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000

    # 1. Exact plateau env / pk_y across fc = 60, 120, 230 Hz at LOW amp (pk_y = 0.003, well below env_out!)
    print("=== 1. Exact plateau env / pk_y across fc = 60, 120, 230 Hz (pk_y ~ 0.003, BELOW env_out!) ===")
    N1 = 1200; K1 = N1 // 6
    for fc, amp in ((60.0, 1.2), (120.0, 0.6), (230.0, 0.3)):
        im = array.array("f", [0.0] * (N1 * 2)); im[0] = amp; im[1] = amp
        o0 = np.array(run_mon3(im, 0, fc=fc), dtype=np.float64)
        o1 = np.array(run_mon3(im, 1, fc=fc), dtype=np.float64)
        lp_f = butt_lp_exact(fc, 2) * 2
        yl = run_bqm(lib, lp_f, array.array("f", [amp] + [0.0]*(N1-1)), 512)
        y8 = [yl[6 * k] for k in range(K1)]
        pk = max(abs(x) for x in y8)
        pk_k = int(np.argmax(np.abs(y8)))
        # Measure ratio on tail k = pk_k+30 .. pk_k+60
        i0, i1 = 6 * (pk_k + 30), 6 * (pk_k + 60)
        r = np.sum(o1[i0:i1] * o0[i0:i1]) / np.sum(o0[i0:i1]**2)
        env_p = r / 400.0
        # Solve 1-pole a1
        lo, hi = 0.1, 0.999999
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            s = 0.001
            for x in y8:
                if abs(x) > s: s = s + mid * (abs(x) - s)
            if s < env_p: lo = mid
            else: hi = mid
        print(f"  fc={fc:5.1f} Hz (pk@k={pk_k:2d}): pk_y={pk:.8f}, env_p={env_p:.8f}, env_p/pk={env_p/pk:.8f} -> 1-pole a1={mid:.8f}")

    # 2. Track env(t) over t = 0..1.0 s on small_imp_0.3 + tiny 1e-5 150Hz probe after t=20ms!
    print("\n=== 2. Track env(t) during the 500 ms HOLD on small_imp_0.3 + tiny 150Hz probe ===")
    N2 = sr  # 1.0 s
    s_pr = array.array("f", [0.0] * (N2 * 2))
    s_pr[0] = 0.3; s_pr[1] = 0.3
    for i in range(960, N2):
        v = 1e-5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_pr[2 * i] = v; s_pr[2 * i + 1] = v
    o0 = np.array(run_mon3(s_pr, 0), dtype=np.float64)
    o1 = np.array(run_mon3(s_pr, 1), dtype=np.float64)
    for t_ms in (30, 50, 100, 200, 300, 400, 480, 495, 505, 520, 600, 800, 950):
        i0 = int(t_ms * 48)
        r = np.sum(o1[i0:i0+480] * o0[i0:i0+480]) / np.sum(o0[i0:i0+480]**2)
        print(f"  t={t_ms:4d} ms (k={t_ms*8:4d}): g_tot={r:.8f}  env={r/400:.8f}")

    # 3. CRITICAL TEST: Second impulse AFTER 500 ms hold expires (at t = 600 ms, k = 4800)!
    #    Compare attack at k = 4800..4820 vs attack at k = 0..20!
    print("\n=== 3. Check 1-sample lag at k=7 vs k=39: What about a SINGLE 1-sample spike at k=0 vs k=10? ===")
    # Also test: On small_imp_0.3, check exact `a_att` of `env_in` vs `env_out`!
    # Check amp=2.0 (where env_out triggered!): what is max(|s_pre|) for amp=2.0?
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)
    yl2 = run_bqm(lib, lp4, array.array("f", [2.0] + [0.0]*599), 512)
    y8_2 = [yl2[6 * k] for k in range(100)]
    v8_2 = array.array("f", [20.0 * abs(x) for x in y8_2])
    s_pre_2 = run_t3(lib, hp1 + hp1 + lp1, v8_2, 512)
    w_bp_2 = run_t3(lib, hp1 + hp1 + lp1 + lp1, v8_2, 512)
    print(f"  amp=2.0: max|y8|={max(abs(x) for x in y8_2):.6f}, max|s_pre(HP+LP0)|={max(abs(x) for x in s_pre_2):.6f}, max|w_bp(HP+LP0+LP1)|={max(abs(x) for x in w_bp_2):.6f}")
    # Remember g_tail(amp=2.0) = 5.6674 -> g_out = 5.6674 / 20 = 0.28337 -> env_out = env_in / 0.28337 = 0.0200518 / 0.28337 = 0.070762!
    print(f"  amp=2.0: implied env_out = {0.0200518 / (5.66739974 / 20.0):.6f}!!")


if __name__ == "__main__":
    main()
