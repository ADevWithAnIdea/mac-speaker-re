import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, lfilter

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # Use p3 = 4, fc = 230 Hz (proven 0-ULP Butt2*Butt2!):
    lp2 = butt_lp_exact(230.0, 2)[0]
    b0, b1, b2, a1, a2 = lp2
    A = [1.0, 2.0 * a1, a1 * a1 + 2.0 * a2, 2.0 * a1 * a2, a2 * a2]
    scale = 1.0 / (6.0 * b0 * b0)
    N = 1024
    xm = array.array("f", [0.0] * N)
    for i, c in enumerate(A):
        xm[i] = f32(c * scale)

    # Also tweak xm[4] by ±1 ULP? Actually even simpler: exact forward substitution using y_lp!
    y_lp = run_t3(lib_bq, [lp2, lp2], xm, 1)
    u = np.array([f32(6.0 * y_lp[6 * k]) for k in range(N // 6 + 1)], dtype=np.float64)
    print(f"u[0] = {u[0]:.10f}, max|u[1:]| = {np.max(np.abs(u[1:])):.4e}")

    # Run ORACLE Monitor=2 at bs=1!
    s_in = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s_in[2 * i] = xm[i]; s_in[2 * i + 1] = xm[i]
    y_obs = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_in, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    # Exact forward substitution to recover pure h_AI[0..N-1]!
    # y_obs[n] = sum_{k=0}^{n//6} u[k] * h_AI[n - 6*k]
    h = np.zeros(N, dtype=np.float64)
    for n in range(N):
        s = y_obs[n]
        for k in range(1, n // 6 + 1):
            s -= u[k] * h[n - 6 * k]
        h[n] = s / u[0]

    print(f"Recovered pure h_AI[0] = {h[0]:.10e} ({f32hex(h[0])}), sum(h) = {np.sum(h):.10f}")

    # Exact 7th-order Prony on h[8..400]!
    M_rows = 350
    Hmat = np.zeros((M_rows, 7), dtype=np.float64)
    rhs = np.zeros(M_rows, dtype=np.float64)
    for r in range(M_rows):
        n = 8 + r
        rhs[r] = -h[n]
        for k in range(7):
            Hmat[r, k] = h[n - 1 - k]
    a_poly, _, _, _ = np.linalg.lstsq(Hmat, rhs, rcond=None)
    a_full = np.concatenate(([1.0], a_poly))
    b_full = np.convolve(a_full, h[:16])[:8]

    h_rec = lfilter(b_full, a_full, np.array([1.0] + [0.0] * (N - 1)))
    snr_rec = 10 * np.log10(np.sum(h**2) / np.sum((h - h_rec)**2))
    print(f"Prony f64 reconstruction SNR vs pure h_AI: {snr_rec:.2f} dB (max_abs={np.max(np.abs(h - h_rec)):.3e})")

    poles = np.roots(a_full)
    zeros = np.roots(b_full)
    real_p = [p.real for p in poles if abs(p.imag) < 1e-6]
    cplx_p = sorted([p for p in poles if p.imag > 1e-6], key=lambda z: abs(z))
    real_z = [z.real for z in zeros if abs(z.imag) < 1e-6]
    cplx_z = sorted([z for z in zeros if z.imag > 1e-6], key=lambda z: -2.0 * z.real, reverse=True)

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    print("\n=== EXACT FACTORED POLES & ZEROS OF APPLE H_AI vs scipy ellip(7, 1, 100, 1/12) ===")
    a1_0 = -real_p[0]
    print(f"  s0: a1={a1_0:+.10f} ({f32hex(a1_0)}) vs scipy {sos_sc[0,4]:+.10f} ({f32hex(sos_sc[0,4])}) [diff={a1_0-sos_sc[0,4]:+.2e}]")
    print(f"      z0={real_z[0]:+.10f}  b0_tot={b_full[0]:.10e} ({f32hex(b_full[0])}) vs scipy {sos_sc[0,0]:.10e} ({f32hex(sos_sc[0,0])})")
    for i, (p, z) in enumerate(zip(cplx_p, cplx_z)):
        a1m, a2m = -2.0 * p.real, abs(p) ** 2
        b1m, b2m = -2.0 * z.real, abs(z) ** 2
        a1s, a2s, b1s = sos_sc[i + 1, 4], sos_sc[i + 1, 5], sos_sc[i + 1, 1]
        print(f"  s{i+1}: b1={b1m:+.10f} ({f32hex(b1m)}) vs scipy {b1s:+.10f} ({f32hex(b1s)}) [diff={b1m-b1s:+.2e}]  (b2={b2m:.10f})")
        print(f"      a1={a1m:+.10f} ({f32hex(a1m)}) vs scipy {a1s:+.10f} ({f32hex(a1s)}) [diff={a1m-a1s:+.2e}]")
        print(f"      a2={a2m:+.10f} ({f32hex(a2m)}) vs scipy {a2s:+.10f} ({f32hex(a2s)}) [diff={a2m-a2s:+.2e}]")

    # ALSO test: Check if the recovered SOS in ALL 24 permutations + gain placements gives 0 ULP on y_obs (bs=1)!!
    from itertools import permutations
    print("\n=== Test recovered float32 SOS (exact Prony poles/zeros) across gain schemes & perms on y_obs (bs=1) ===")
    up_f32 = array.array("f", [0.0] * N)
    for k in range(N // 6):
        up_f32[6 * k] = f32(6.0 * y_lp[6 * k])
    y_obs_f32 = array.array("f", y_obs)

    base = [(1.0, 1.0, 0.0, a1_0, 0.0)]
    for p, z in zip(cplx_p, cplx_z):
        base.append((1.0, -2.0 * z.real, 1.0, -2.0 * p.real, abs(p) ** 2))
    g_tot = b_full[0]

    # Try: (a) all gain on s0, (b) unity-DC per section, (c) equal g^(1/4), (d) 6*g on s0
    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    schemes = {
        "all_s0": [scale_s(base[0], g_tot)] + [scale_s(base[i], 1.0) for i in (1, 2, 3)],
        "unity_DC": [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in base],
        "equal_g1/4": [scale_s(s, g_tot ** 0.25) for s in base],
    }
    for name, secs in schemes.items():
        best = (-1e9, None)
        for perm in permutations(range(4)):
            cand = [secs[i] for i in perm]
            pred = run_t3(lib_bq, cand, up_f32, 1)
            c = oracle.compare_f32(y_obs_f32, pred)
            if c["snr_db"] > best[0]:
                best = (c["snr_db"], perm, c)
        print(f"  {name:12s}: perm={best[1]}  SNR={best[0]:7.2f} dB  diffs={best[2]['diffs']}/{best[2]['n']}  max_ulp={best[2]['max_ulp']}  max_abs={best[2]['max_abs']:.3e}")


if __name__ == "__main__":
    main()
