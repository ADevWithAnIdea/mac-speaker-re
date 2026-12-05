import array
import ctypes
import math
import sys
from pathlib import Path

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


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)

    # Generate 60 Hz sine amp=0.004, N=1800 (37.5 ms = 300 samples @ 8kHz), p3=4 fc=230 p5=4 p6=4 NLD=1
    N = 1800
    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
        xm[i] = v

    m0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]
    m1 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 2, 230.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 9, 1.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    y_lp = run_bqm(lib, lp4, xm, 512)
    y_8k = [y_lp[i] for i in range(0, N, 6)]
    bp_8k = butt_sos_bg(230.0, 2, True, 8000.0) * 2 + butt_sos_bg(374.98126220703125, 2, False, 8000.0) * 2
    w0_8k = run_t3(lib, bp_8k, array.array("f", [abs(x) for x in y_8k]), 512)

    # First sanity check m0!
    up0 = array.array("f", [0.0]) * N
    for k in range(len(w0_8k)):
        up0[6 * k] = f32(6.0 * w0_8k[k])
    pred0 = run_t3(lib, ell7, up0, 512)
    print("Sanity check m0 (ALC=0, NLD=1):", oracle.fmt_cmp("", oracle.compare_f32(m0, pred0)))

    def eval_env_fn(env_arr):
        up = array.array("f", [0.0]) * N
        for k in range(len(w0_8k)):
            g_tot = 400.0 * env_arr[k]  # g_in=20, env_out=0.05 => 20/0.05 = 400!
            up[6 * k] = f32(6.0 * w0_8k[k] * g_tot)
        pred = run_t3(lib, ell7, up, 512)
        return oracle.compare_f32(m1, pred)

    # Test Model 1: Instant peak-hold + 1-pole smoother (a_atk)
    print("\n=== Model 1: Instant peak-hold + 1-pole smoother (a_atk) ===")
    for a in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.8, 1.0):
        pk = 0.001; env = 0.001; arr = []
        for x in y_8k:
            ax = abs(x)
            if ax > pk: pk = ax
            env = env + a * (pk - env)
            arr.append(env)
        c = eval_env_fn(arr)
        print(f"  1-pole a={a:.3f}: SNR={c['snr_db']:6.2f} dB max_abs={c['max_abs']:.3e}")

    # Test Model 2: Peak-hold (attack a1) + 1-pole smoother (attack a2), with constraint a1*a2 = 0.000229475?
    # Wait: first check WITHOUT constraint: 2 cascaded 1-poles (a1, a2) on instant peak!
    print("\n=== Model 2: Instant peak-hold + 2-pole Butterworth/cascaded smoother ===")
    for a in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        pk = 0.001; s1 = 0.001; s2 = 0.001; arr = []
        for x in y_8k:
            ax = abs(x)
            if ax > pk: pk = ax
            s1 = s1 + a * (pk - s1)
            s2 = s2 + a * (s1 - s2)
            arr.append(s2)
        c = eval_env_fn(arr)
        print(f"  2-pole a={a:.3f} (a^2={a*a:.4f}): SNR={c['snr_db']:6.2f} dB max_abs={c['max_abs']:.3e}")

    # Test Model 3: Peak-hold with attack a1 = 1 - alpha1, smoothed by 1-pole a2 (testing a1=0.83333 -> a2=0.000275 vs general a1, a2!)
    print("\n=== Model 3: 2-stage (s1 attacks with a1, s2 smooths with a2) grid search ===")
    best = (-1e9, None)
    for a1 in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.833333, 0.9, 1.0):
        for a2 in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0):
            s1 = 0.001; s2 = 0.001; arr = []
            for x in y_8k:
                ax = abs(x)
                if ax > s1: s1 = s1 + a1 * (ax - s1)
                s2 = s2 + a2 * (s1 - s2)
                arr.append(s2)
            c = eval_env_fn(arr)
            if c["snr_db"] > best[0]:
                best = (c["snr_db"], (a1, a2, c["max_abs"]))
    print(f"  Best Model 3: SNR={best[0]:.2f} dB, a1={best[1][0]}, a2={best[1][1]}, max_abs={best[1][2]:.3e}")

    # Test Model 4: WAIT A SECOND!! What if `a_atk` IS `0.833333` (`1/1.2`!) AND `env_in` IS `s1`, NOT `s2`?!
    # No, wait: if `env_in` was `s1` (with `a1 = 0.833333`), then at k=0 `env_in[0]` would jump by `0.8333 * (y0 - 0.001)` -> 3600x BIGGER than `0.0002295`!!
    # WAIT A SECOND!! CHECK `s1` WITH `a1 = 0.01515` (i.e. `a1^2 = 0.0002295`)? Let's test `a1 = 0.01515` in Model 3!
    for a1, a2 in [(0.01515, 0.01515), (0.0002295, 1.0), (1.0, 0.0002295), (0.833333, 0.0002754)]:
        s1 = 0.001; s2 = 0.001; arr = []
        for x in y_8k:
            ax = abs(x)
            if ax > s1: s1 = s1 + a1 * (ax - s1)
            s2 = s2 + a2 * (s1 - s2)
            arr.append(s2)
        c = eval_env_fn(arr)
        print(f"  Check (a1={a1}, a2={a2}): SNR={c['snr_db']:6.2f} dB max_abs={c['max_abs']:.3e}")

    # Test Model 5: WHAT IF `env_in` IS UPDATED *ONLY* WITH `a_atk = 1 - exp(-1/(8000*tau))` IN *BOTH* STAGES,
    # OR WHAT IF `env_in` USES A **HOLD + 1-POLE** FOR STAGE 1 AND A **2ND-ORDER LPF** FOR STAGE 2?!
    # Wait: why did `Model 3` best give whatever SNR it gave? Let's ALSO test **2nd-order Butterworth LPF** on instant peak!
    print("\n=== Model 5: Instant peak-hold + 2nd-order Butterworth LPF (fc = 20..500 Hz @ 8 kHz) ===")
    for f_sm in (30, 39, 50, 80, 100, 150, 200, 300, 500):
        pk = 0.001; pks = []
        for x in y_8k:
            ax = abs(x)
            if ax > pk: pk = ax
            pks.append(pk)
        # Filter pks - 0.001 through 2nd-order Butt LP at f_sm (sr=8000) and add 0.001!
        sos = butt_sos_bg(float(f_sm), 2, False, 8000.0)
        dp = array.array("f", [v - 0.001 for v in pks])
        df = run_t3(lib, sos, dp, 512)
        arr = [0.001 + v for v in df]
        c = eval_env_fn(arr)
        print(f"  Butt2 LP fc={f_sm:4d} Hz (b0={sos[0][0]:.6f}): SNR={c['snr_db']:6.2f} dB max_abs={c['max_abs']:.3e}")

    # Test Model 6: WAIT A SECOND!! WHAT IF `s1` HAS A **SLOWER ATTACK** THAN `s2`, OR **BLOCK/HOP**?
    # No, we proved `bs = 48, 96, 192, 384` are 0-ULP identical!
    # WHAT IF **`g_in` USES `s1` (OR `|x|`) AND `env_in` USES `s1` FILTERED BY `2-pole`**, OR WHAT IF **`env_in` IS `1-pole` WITH `attack = 0.5 ms` AND `g_tot(0)` HAD A *DIFFERENT* FORMULA AT `k = 0`**?!
    # Let's print the EXACT residual of the best model vs `m1`!


if __name__ == "__main__":
    main()
