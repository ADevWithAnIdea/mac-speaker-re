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

    # 1. Inspect residual of Model Y (a1 = 0.850) on small_imp_0.3 and sin_60Hz!
    N1 = 600; K1 = 100
    im1 = array.array("f", [0.0] * (N1 * 2)); im1[0] = 0.3; im1[1] = 0.3
    xm1 = array.array("f", [0.3] + [0.0] * (N1 - 1))
    m1_1 = np.array(run_mon3(im1, 1), dtype=np.float64)
    y_lp1 = run_bqm(lib, lp4, xm1, 512)
    y_8k1 = [y_lp1[6 * k] for k in range(K1)]
    v_8k1 = array.array("f", [abs(x) for x in y_8k1])
    s_pre1 = run_t3(lib, hp1 + hp1 + lp1, v_8k1, 512)

    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    # Test Model Y with a1 in 0.846..0.854 AND test 2-stage where s2 uses (a2) vs (1.0)
    print("=== 1. Fine sweep Model Y on small_imp_0.3 (and check peak error location!) ===")
    for a1 in (0.847, 0.848, 0.849, 0.850, 0.851, 0.852):
        s1 = 0.001; s2 = 0.001; hold = 0; env = []
        for x in y_8k1:
            ax = abs(x)
            was_h = hold > 0
            if ax > s1: s1 = s1 + a1 * (ax - s1); hold = 4000
            elif hold > 0: hold -= 1
            else: s1 = s1 + a_rel * (ax - s1)
            s2 = s1 if was_h else (s2 + a_rel * (s1 - s2))
            env.append(s2)
        s_g = array.array("f", [f32(s_pre1[k] * 400.0 * env[k]) for k in range(K1)])
        w = run_t3(lib, lp1, s_g, 512)
        up = array.array("f", [0.0] * N1)
        for k in range(K1): up[6 * k] = f32(6.0 * w[k])
        pred = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
        err = m1_1 - pred
        snr = 10 * np.log10(np.sum(m1_1**2) / np.sum(err**2))
        pk_n = int(np.argmax(np.abs(err)))
        print(f"  a1={a1:.4f}: SNR={snr:6.2f} dB, max_err={err[pk_n]:+.4e} at n={pk_n} (k={pk_n/6:.1f}), m1={m1_1[pk_n]:+.4e}, env[16]={env[16]:.7f}")

    # 2. WAIT A SECOND! Check where the error IS for a1=0.850!
    #    Check the steady-state tail (n = 300..600, k = 50..100) vs attack (n = 0..180, k = 0..30)!
    s1 = 0.001; s2 = 0.001; hold = 0; env = []
    for x in y_8k1:
        ax = abs(x)
        was_h = hold > 0
        if ax > s1: s1 = s1 + 0.85 * (ax - s1); hold = 4000
        elif hold > 0: hold -= 1
        else: s1 = s1 + a_rel * (ax - s1)
        s2 = s1 if was_h else (s2 + a_rel * (s1 - s2))
        env.append(s2)
    s_g = array.array("f", [f32(s_pre1[k] * 400.0 * env[k]) for k in range(K1)])
    w = run_t3(lib, lp1, s_g, 512)
    up = array.array("f", [0.0] * N1)
    for k in range(K1): up[6 * k] = f32(6.0 * w[k])
    pred = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
    err = m1_1 - pred
    print("\n=== 2. Error profile of Model Y(a1=0.850) on small_imp_0.3 ===")
    for k0 in range(0, 100, 10):
        n0, n1 = 6*k0, 6*(k0+10)
        e_rms = math.sqrt(np.mean(err[n0:n1]**2))
        m_rms = math.sqrt(np.mean(m1_1[n0:n1]**2))
        print(f"  k={k0:2d}..{k0+9:2d}: m1_rms={m_rms:.4e}  err_rms={e_rms:.4e}  local_SNR={20*math.log10(max(m_rms,1e-30)/max(e_rms,1e-30)):6.2f} dB")

    # 3. ALSO CHECK: What is the EXACT FINAL plateau env[50..99] on small_imp_0.3?!
    #    Compare m1_1[300:600] / m0_1[300:600]!!
    m0_1 = np.array(run_mon3(im1, 0), dtype=np.float64)
    ratio_tail = np.sum(m1_1[300:600] * m0_1[300:600]) / np.sum(m0_1[300:600]**2)
    print(f"\n  EXACT plateau g_tot on tail (k=50..99) = {ratio_tail:.8f} -> env_plateau = {ratio_tail/400:.8f}")
    print(f"  Model Y(0.850) plateau = {env[50]:.8f}  (peak y_8k = {max(y_8k1):.8f} at k={int(np.argmax(y_8k1))})")

    # 4. CHECK A SUPER-CLEAN STEP-LIKE TEST: Find exact plateau env for amp = 0.3 with a1!
    #    WAIT A SECOND! Look at y_8k1[14..17]:
    #    What value of a1 gives the EXACT plateau env = ratio_tail / 400?!
    print("\n=== 3. Solve EXACT a1 from plateau env on small_imp_0.3!! ===")
    target_env = ratio_tail / 400.0
    # Wait: test BOTH (a) 1-pole s1 with attack a1, AND (b) 2-stage s1 (a1) -> s2 (a2)
    for lo, hi in [(0.7, 0.99)]:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            s1 = 0.001
            for x in y_8k1:
                if abs(x) > s1: s1 = s1 + mid * (abs(x) - s1)
            if s1 < target_env: lo = mid
            else: hi = mid
    print(f"  1-pole a1 that hits exact plateau {target_env:.8f}: a1 = {mid:.8f}")

    # 5. NOW TEST Model Y with s2 = s1 vs s2 += a2*(s1-s2) when was_h, WITH a1 and a2 BOTH swept around (0.85..1.0)!
    print("\n=== 4. 2D grid (a1, a2) for Model Y (with prev_hold) on small_imp_0.3 ===")
    best = (-1e9, None)
    for a1 in (0.84, 0.85, 0.86, 0.88, 0.90, 0.917915, 0.95, 0.98, 1.0):
        for a2 in (0.84, 0.85, 0.86, 0.88, 0.90, 0.917915, 0.95, 0.98, 1.0):
            s1 = 0.001; s2 = 0.001; hold = 0; env = []
            for x in y_8k1:
                ax = abs(x)
                was_h = hold > 0
                if ax > s1: s1 = s1 + a1 * (ax - s1); hold = 4000
                elif hold > 0: hold -= 1
                else: s1 = s1 + a_rel * (ax - s1)
                c = a2 if was_h else a_rel
                s2 = s2 + c * (s1 - s2)
                env.append(s2)
            s_g = array.array("f", [f32(s_pre1[k] * 400.0 * env[k]) for k in range(K1)])
            w = run_t3(lib, lp1, s_g, 512)
            up = array.array("f", [0.0] * N1)
            for k in range(K1): up[6 * k] = f32(6.0 * w[k])
            pred = np.array(run_t3(lib, ell7, up, 512), dtype=np.float64)
            snr = 10 * np.log10(np.sum(m1_1**2) / np.sum((m1_1 - pred)**2))
            if snr > best[0]: best = (snr, (a1, a2, env[50]))
    print(f"  Best (a1, a2): SNR = {best[0]:.2f} dB at a1={best[1][0]}, a2={best[1][1]} (plateau={best[1][2]:.8f} vs target={target_env:.8f})")

    # 6. WAIT A SECOND! TEST WHAT HAPPENS WHEN WE REMOVE `was_h` AT k=7 ONLY VS USE `a_rel` ON FIRST SAMPLE,
    #    AND ALSO TEST IF `s1` UPDATES WITH `a_att` EVEN WHEN `hold == 0` OR IF `s1` HAS **A COMPLETELY DIFFERENT RULE**:
    #    WHAT IF `s1` IS **INSTANT** (`s1 = max(s1, |y|)`), AND `env` IS A **LOW-PASS FILTER** OF `s1` WITH `b0 = 0.00022946`?!
    #    No, already disproved — wait: WHAT IF `s1` HAS A **1-SAMPLE DELAY** IN `s2`?!
    #    CHECK `s1[k-1]` vs `s1[k]`! Wait: in Model Y, at k=7, `was_h = False` gave `s2[7] = 0.00100003`,
    #    and at k=8, `was_h = True` gave `s2[8] = s1[8]`.
    #    WHAT IF AT k=7..16, `s1` IS UPDATED **BEFORE** `s2` vs **AFTER** `s2`?
    #    Wait: print `env_ModelY[k]` vs `NNLS[k]` for k=6..18 AND check `k=35..50`!
    print("\n=== 5. Check residual of Model Y(0.85) on small_imp_0.3 at n=36..132 (k=6..22) ===")
    for k in range(6, 22):
        n = 6 * k
        print(f"  k={k:2d}: y_8k={y_8k1[k]:.6f}  env_Y={env[k]:.7f}  m1[n]={m1_1[n]:+.5e}  pred[n]={pred[n]:+.5e}  err[n]={err[n]:+.3e}")


if __name__ == "__main__":
    main()
