import array
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import ellip, sosfilt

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
    # First check exact LR4_LP(230) cancellation + exact forward-sub recovery of pure h_AI!
    lp2 = butt_lp_exact(230.0, 2)[0]
    b0, b1, b2, a1, a2 = lp2
    A = [1.0, 2.0 * a1, a1 * a1 + 2.0 * a2, 2.0 * a1 * a2, a2 * a2]
    scale = 1.0 / (6.0 * b0 * b0)
    N = 1024
    xm = array.array("f", [0.0] * N)
    for i, c in enumerate(A):
        xm[i] = f32(c * scale)

    y_lp = run_t3(lib_bq, [lp2, lp2], xm, 1)
    u = np.array([f32(6.0 * y_lp[6 * k]) for k in range(N // 6 + 1)], dtype=np.float64)

    s_in = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s_in[2 * i] = xm[i]; s_in[2 * i + 1] = xm[i]
    y_obs = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_in, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    # Pure h_AI via exact forward substitution!
    h = np.zeros(N, dtype=np.float64)
    for n in range(N):
        s = y_obs[n]
        for k in range(1, n // 6 + 1):
            s -= u[k] * h[n - 6 * k]
        h[n] = s / u[0]

    # Check how close scipy ellip(7, 1, 100, 1/12) ALREADY is to pure h[0..512]!
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    imp = np.zeros(N, dtype=np.float64); imp[0] = 1.0
    h_sc = sosfilt(sos_sc, imp)
    snr_sc = 10 * np.log10(np.sum(h[:512]**2) / np.sum((h[:512] - h_sc[:512])**2))
    print(f"Pure h_AI[0..512] vs scipy ellip(7, 1, 100, 1/12): SNR = {snr_sc:.2f} dB, max_abs = {np.max(np.abs(h[:512] - h_sc[:512])):.3e}")

    # Wait: check y_obs[0..512] directly (no forward sub needed! Just pass up_f64 through sosfilt!)
    up_f64 = np.zeros(N, dtype=np.float64)
    for k in range(N // 6):
        up_f64[6 * k] = f32(6.0 * y_lp[6 * k])
    y_sc = sosfilt(sos_sc, up_f64)
    snr_ysc = 10 * np.log10(np.sum(y_obs[:512]**2) / np.sum((y_obs[:512] - y_sc[:512])**2))
    print(f"y_obs[0..512] vs scipy ellip(7, 1, 100, 1/12) on up_f64: SNR = {snr_ysc:.2f} dB")

    # Now run nonlinear least squares on the 11 SOS params directly on pure h[0..512]!
    p0 = [sos_sc[0, 0], sos_sc[0, 4]]
    for i in range(1, 4):
        p0.extend([sos_sc[i, 1], sos_sc[i, 4], sos_sc[i, 5]])

    def unpack(p):
        sos = np.zeros((4, 6), dtype=np.float64)
        sos[0] = [p[0], p[0], 0.0, 1.0, p[1], 0.0]
        for i in range(3):
            b1_, a1_, a2_ = p[2 + 3*i : 5 + 3*i]
            sos[i + 1] = [1.0, b1_, 1.0, 1.0, a1_, a2_]
        return sos

    res = least_squares(lambda p: h[:512] - sosfilt(unpack(p), imp[:512]), p0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    snr_fit = 10 * np.log10(np.sum(h[:512]**2) / np.sum(res.fun**2))
    print(f"\n=== 11-param exact SOS fit on PURE h_AI[0..512]: SNR = {snr_fit:.2f} dB, max_abs = {np.max(np.abs(res.fun)):.3e} ===")
    print(f"  g_tot: fit={res.x[0]:.10e} ({f32hex(res.x[0])}) | scipy={p0[0]:.10e} ({f32hex(p0[0])})  rel={(res.x[0]-p0[0])/p0[0]:+.3e}")
    print(f"  s0 a1: fit={res.x[1]:+.10f} ({f32hex(res.x[1])}) | scipy={p0[1]:+.10f} ({f32hex(p0[1])})  diff={res.x[1]-p0[1]:+.3e}")
    for i in range(3):
        b1f, a1f, a2f = res.x[2+3*i : 5+3*i]
        b1s, a1s, a2s = p0[2+3*i : 5+3*i]
        print(f"  s{i+1} b1: fit={b1f:+.10f} ({f32hex(b1f)}) | scipy={b1s:+.10f} ({f32hex(b1s)})  diff={b1f-b1s:+.3e}")
        print(f"  s{i+1} a1: fit={a1f:+.10f} ({f32hex(a1f)}) | scipy={a1s:+.10f} ({f32hex(a1s)})  diff={a1f-a1s:+.3e}")
        print(f"  s{i+1} a2: fit={a2f:+.10f} ({f32hex(a2f)}) | scipy={a2s:+.10f} ({f32hex(a2s)})  diff={a2f-a2s:+.3e}")

    # Also test 12-param (allow b2 != 1 on 2nd-order sections) and test exact (Rp, Rs, fp) fit on PURE h_AI[0..512]!
    res_3 = least_squares(
        lambda q: h[:512] - sosfilt(ellip(7, q[0], q[1], q[2] / 24000.0, output="sos"), imp[:512]),
        [1.0, 100.0, 2000.0], xtol=1e-14, ftol=1e-14
    )
    snr_3 = 10 * np.log10(np.sum(h[:512]**2) / np.sum(res_3.fun**2))
    print(f"\n=== 3-param ellip(7, Rp, Rs, fp/24000) fit on PURE h_AI[0..512]: SNR = {snr_3:.2f} dB ===")
    print(f"  Rp = {res_3.x[0]:.10f} dB,  Rs = {res_3.x[1]:.10f} dB,  fp = {res_3.x[2]:.10f} Hz")

    # Test the fitted float32 SOS in run_t3 across gain schemes & all 24 permutations on y_obs (bs=1)!!
    up_f32 = array.array("f", [f32(v) for v in up_f64])
    y_obs_f32 = array.array("f", y_obs)

    base = [(1.0, 1.0, 0.0, res.x[1], 0.0)]
    for i in range(3):
        b1f, a1f, a2f = res.x[2+3*i : 5+3*i]
        base.append((1.0, b1f, 1.0, a1f, a2f))
    g_tot = res.x[0]

    def scale_s(s, g):
        return (f32(s[0]*g), f32(s[1]*g), f32(s[2]*g), f32(s[3]), f32(s[4]))

    schemes = {
        "all_s0": [scale_s(base[0], g_tot)] + [scale_s(base[i], 1.0) for i in (1, 2, 3)],
        "unity_DC": [scale_s(s, (1.0 + s[3] + s[4]) / (s[0] + s[1] + s[2])) for s in base],
        "equal_g1/4": [scale_s(s, g_tot ** 0.25) for s in base],
    }
    print("\n=== Test fitted f32 SOS across gain schemes & perms on y_obs (bs=1) ===")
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
