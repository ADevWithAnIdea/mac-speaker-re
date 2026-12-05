import array
import ctypes
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_bqm
from explore33 import butt_lp_exact

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def measure_gtot_at_k(base_mono, ks, eps=1.0, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0):
    """Measure exact g_tot[k] via causal impulse perturbation at n = 6*k."""
    N = len(base_mono)
    s_base = array.array("f", [0.0] * (N * 2))
    for i, v in enumerate(base_mono):
        s_base[2 * i] = v; s_base[2 * i + 1] = v
    m0_base = run_mon3(s_base, 0, nld=nld, fc=fc, p3=p3, p5=p5, p6=p6)
    m1_base = run_mon3(s_base, 1, nld=nld, fc=fc, p3=p3, p5=p5, p6=p6)

    # First measure reference impulse gain at n=0 on a tiny positive baseline (where g_tot=0.4)
    s_ref = array.array("f", [0.0] * (N * 2))
    s_ref[0] = eps; s_ref[1] = eps
    m0_imp = run_mon3(s_ref, 0, nld=nld, fc=fc, p3=p3, p5=p5, p6=p6)
    d0_ref = m0_imp[0]  # = eps * h_lp[0] * h_bp[0] * 6 * h_AI[0]

    res = []
    for k in ks:
        n = 6 * k
        s_p = array.array("f", s_base)
        s_p[2 * n] += eps; s_p[2 * n + 1] += eps
        m0_p = run_mon3(s_p, 0, nld=nld, fc=fc, p3=p3, p5=p5, p6=p6)
        m1_p = run_mon3(s_p, 1, nld=nld, fc=fc, p3=p3, p5=p5, p6=p6)
        dm0 = m0_p[n] - m0_base[n]
        dm1 = m1_p[n] - m1_base[n]
        g_est = dm1 / dm0 if abs(dm0) > 1e-25 else float("nan")
        res.append((k, dm0 / d0_ref, g_est))
    return res


def main():
    sr = 48000
    lp4 = butt_lp_exact(230.0, 2) * 2
    # Check h_lp[0]
    imp = array.array("f", [1.0] + [0.0] * 63)
    h_lp = run_bqm(lib, lp4, imp, 64)
    print(f"h_lp[0] = {h_lp[0]:.8e}, so eps=1.0 perturbs y_8k[k] by {h_lp[0]:.4e}")

    # Experiment A: DC step x[n] = 0.004 for n >= 0!
    N = 480  # K = 80 samples at 8 kHz (10 ms)
    step = array.array("f", [0.004] * N)
    y_lp = run_bqm(lib, lp4, step, 512)
    y_8k = [y_lp[6 * k] for k in range(N // 6)]

    # Use eps = 0.01 -> perturbs y_8k[k] by 0.01 * 5.04e-8 = 5e-10 (completely negligible to env!)
    print("\n=== Experiment A: DC step 0.004 -> exact g_tot[k] via causal delta perturbation ===")
    ks = list(range(0, 45)) + [50, 55, 60, 65, 70, 75]
    res = measure_gtot_at_k(step, ks, eps=0.1)
    for k, sgn, g in res:
        env_est = g / 400.0
        print(f"  k={k:2d}: y_8k={y_8k[k]:.6f}  sgn={sgn:+.4f}  g_tot={g:.8f}  env_in={env_est:.8f}")

    # Experiment B: Instant spike at k=0! Make y_8k[0] = 0.01, and y_8k[1..] small:
    # Actually just x[0] = 0.01 / h_lp[0] = 1.98e5? No, LR4_LP(230) rings to 1000x larger at k=3..10!
    # Instead, let's set fc = 2000 Hz? Wait: check max allowed fc for param 2!
    # Or use a 1-sample spike in x at n=0 with small amplitude so peak y_8k = 0.01:
    # Let's check max(h_lp) first!
    h_lp_long = run_bqm(lib, lp4, array.array("f", [1.0] + [0.0] * 479), 512)
    pk_hlp = max(abs(v) for v in h_lp_long)
    print(f"\nmax(|h_lp|) = {pk_hlp:.6e}")

    # Experiment C: 60 Hz sine amp=0.004, exact g_tot[k] at k=20..55!
    N2 = 420
    sin60 = array.array("f", [0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr) for i in range(N2)])
    y_lp2 = run_bqm(lib, lp4, sin60, 512)
    y_8k2 = [y_lp2[6 * k] for k in range(N2 // 6)]
    print("\n=== Experiment C: 60 Hz sine amp=0.004 -> exact g_tot[k] ===")
    res2 = measure_gtot_at_k(sin60, list(range(20, 56)), eps=0.1)
    for k, sgn, g in res2:
        env_est = g / 400.0
        print(f"  k={k:2d}: y_8k={y_8k2[k]:+.6f}  sgn={sgn:+.4f}  g_tot={g:.8f}  env_in={env_est:.8f}")


if __name__ == "__main__":
    main()
