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


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    N = 2400

    # Test 1: Tiny sine (amp = 0.0005 < 0.001), NLD=1 (linear in positive scale!)
    s_tiny = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.0005 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_tiny[2 * i] = v; s_tiny[2 * i + 1] = v
    m0_t = run_mon3(s_tiny, 0)
    m1_t = run_mon3(s_tiny, 1)
    m0_scaled = array.array("f", [0.4 * x for x in m0_t])
    c_tiny = oracle.compare_f32(m1_t, m0_scaled)
    print(f"=== Test 1: amp=0.0005 (<0.001), NLD=1: m1 vs 0.4*m0 ===")
    print(" ", c_tiny)
    print("  first 15 ratios m1/m0:", [f"{m1_t[i]/m0_t[i]:.8f}" if abs(m0_t[i]) > 1e-12 else "0" for i in range(0, 90, 6)])

    # Check amp = 0.0005 with NLD=3 as well!
    # For small u = 20*x (up to 0.01), tanh(0.8*20*x) != 20*tanh(0.8*x) slightly, so check amp=1e-5:
    s_xt = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 1e-5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_xt[2 * i] = v; s_xt[2 * i + 1] = v
    m0_n3 = run_mon3(s_xt, 0, nld=3.0)
    m1_n3 = run_mon3(s_xt, 1, nld=3.0)
    c_n3 = oracle.compare_f32(m1_n3, array.array("f", [0.4 * x for x in m0_n3]))
    print(f"=== Test 1b: amp=1e-5, NLD=3: m1 vs 0.4*m0 ===")
    print(" ", c_n3)

    # Test 2: Inspect amp = 0.004, 60 Hz, NLD=1 around n=0..400
    s_004 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.004 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_004[2 * i] = v; s_004[2 * i + 1] = v
    m0_4 = run_mon3(s_004, 0)
    m1_4 = run_mon3(s_004, 1)
    print("\n=== Test 2: amp=0.004, 60 Hz, NLD=1: m1 vs m0 at k=0..50 (every 6th sample) ===")
    for k in range(55):
        n = 6 * k
        r = m1_4[n] / m0_4[n] if abs(m0_4[n]) > 1e-12 else float("nan")
        print(f"  k={k:2d} (n={n:3d}): m0={m0_4[n]:+.6e}  m1={m1_4[n]:+.6e}  m1/m0={r:+.6f}")

    # Test 3: Look at amp = 0.004 vs amp = 0.002 vs amp = 0.008 at 60 Hz NLD=1!
    print("\n=== Test 3: Check m1/m0 at k=40..100 for amps 0.001, 0.002, 0.004, 0.01, 0.04 (NLD=1) ===")
    for amp in (0.0005, 0.001, 0.002, 0.004, 0.01, 0.04, 0.1, 0.5):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v
        m0 = run_mon3(s, 0)
        m1 = run_mon3(s, 1)
        # Print RMS ratio and correlation (normalized dot product) over second half n=1200..2400
        a = m0[1200:]; b = m1[1200:]
        na = math.sqrt(sum(x*x for x in a))
        nb = math.sqrt(sum(x*x for x in b))
        dot = sum(x*y for x, y in zip(a, b))
        corr = dot / (na * nb) if na > 0 and nb > 0 else 0.0
        print(f"  amp={amp:7.4f}: rms(m1)/rms(m0)={nb/na:.6f}, corr(m0,m1)={corr:.8f}, rms(m1)={nb/math.sqrt(len(b)):.6e}")


if __name__ == "__main__":
    main()
