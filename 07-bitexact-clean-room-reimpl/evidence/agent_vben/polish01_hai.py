import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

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
    # Denominator is (1 + a1*z^-1 + a2*z^-2)^2 = 1 + 2a1 z^-1 + (a1^2+2a2) z^-2 + 2a1*a2 z^-3 + a2^2 z^-4
    # Feeding x[0..4] = A(z) cancels ALL poles of LR4_LP so y_lp[n] == 0 for ALL n >= 5 (hence y_8k[k] == 0 for ALL k >= 1)!
    lp2 = butt_lp_exact(230.0, 2)[0]
    b0, b1, b2, a1, a2 = lp2
    print(f"Butt2_LP(230): b0={b0:.9e}, a1={a1:.9f}, a2={a2:.9f}")

    # Polynomial A(z) = (1 + a1 z^-1 + a2 z^-2)^2
    A = [1.0, 2.0 * a1, a1 * a1 + 2.0 * a2, 2.0 * a1 * a2, a2 * a2]
    # Scale so y_lp[0] * 6 = 1.0! (y_lp[0] = b0^2 * scale)
    scale = 1.0 / (6.0 * b0 * b0)
    N = 1024
    xm = array.array("f", [0.0] * N)
    for i, c in enumerate(A):
        xm[i] = f32(c * scale)

    # Verify our y_lp[0..18] using exact t3!
    y_lp = run_t3(lib_bq, [lp2, lp2], xm, 1)
    print("Check our y_lp[0..12] (should be 1/6 at n=0, ~0 for n>=5!):")
    for i in range(13):
        print(f"  y_lp[{i:2d}] = {y_lp[i]:+.8e}")

    # Now run ORACLE Monitor=2 at bs=1 (pure scalar TDF-II!) AND bs=512!
    s_in = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s_in[2 * i] = xm[i]; s_in[2 * i + 1] = xm[i]

    h_bs1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_in, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    # Check if y_lp[6] leaked at all by comparing with p3 = 2 (only 2 poles -> even cleaner, 3-sample FIR!)
    k1 = math.tan(math.pi * 230.0 / 48000.0)
    a1_1 = f32((k1 - 1.0) / (k1 + 1.0))
    b0_1 = f32(k1 / (1.0 + k1))
    # For p3=2 (LR2 LP = Butt1*Butt1), polarity = (-1)^1 = -1!
    A1 = [1.0, 2.0 * a1_1, a1_1 * a1_1]
    scale1 = -1.0 / (6.0 * b0_1 * b0_1)
    xm1 = array.array("f", [0.0] * N)
    for i, c in enumerate(A1):
        xm1[i] = f32(c * scale1)
    s_in1 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s_in1[2 * i] = xm1[i]; s_in1[2 * i + 1] = xm1[i]
    h_p3_2 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_in1, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 2.0)
    ]), 2)[0], dtype=np.float64)

    # Normalize both to peak = 1 or compare h_bs1 vs h_p3_2 directly!
    c_cmp = oracle.compare_f32(array.array("f", h_bs1), array.array("f", h_p3_2))
    print(f"\nCompare pure H_AI extracted via p3=4 vs p3=2: SNR={c_cmp['snr_db']:.2f} dB, max_abs={c_cmp['max_abs']:.3e}")
    print(f"  h_bs1[0]  = {h_bs1[0]:.10e} ({f32hex(h_bs1[0])})")
    print(f"  h_p3_2[0] = {h_p3_2[0]:.10e} ({f32hex(h_p3_2[0])})")
    print(f"  sum(h_p3_2) = {np.sum(h_p3_2):.10f} (should be 1.00000000 for unity DC!)")

    # Exact Prony / Steiglitz-McBride / linear prediction of order 7 on h_p3_2[8..400]!
    # Since h[n] satisfies h[n] + sum_{k=1}^7 a_k h[n-k] = 0 for ALL n >= 8 (7th-order IIR, num degree 7!):
    M_rows = 300
    Hmat = np.zeros((M_rows, 7), dtype=np.float64)
    rhs = np.zeros(M_rows, dtype=np.float64)
    for r in range(M_rows):
        n = 8 + r
        rhs[r] = -h_p3_2[n]
        for k in range(7):
            Hmat[r, k] = h_p3_2[n - 1 - k]
    a_poly, _, _, _ = np.linalg.lstsq(Hmat, rhs, rcond=None)
    a_full = np.concatenate(([1.0], a_poly))
    # Compute b_poly = conv(a_full, h)[0..7]!
    b_full = np.convolve(a_full, h_p3_2[:16])[:8]

    # Factor poles and zeros!
    poles = np.roots(a_full)
    zeros = np.roots(b_full)
    # Sort poles by radius
    poles = sorted(poles, key=lambda z: (abs(z.imag) > 1e-6, abs(z)))
    zeros = sorted(zeros, key=lambda z: (abs(z.imag) > 1e-6, z.real))

    print("\n=== EXACT FACTORED POLES & ZEROS OF H_AI (from Prony on pure h_AI[0..308]) ===")
    from scipy.signal import ellip
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")

    # Group real pole & conjugate pairs into SOS sections!
    real_p = [p.real for p in poles if abs(p.imag) < 1e-6]
    cplx_p = [p for p in poles if p.imag > 1e-6]
    cplx_p.sort(key=lambda z: abs(z))
    real_z = [z.real for z in zeros if abs(z.imag) < 1e-6]
    cplx_z = [z for z in zeros if z.imag > 1e-6]
    cplx_z.sort(key=lambda z: -z.real)  # largest Re(z) -> smallest b1 = -2*Re(z) -> Wait scipy orders by pole radius!

    print(f"  Real pole:   meas={real_p[0]:+.10f}  -> a1={-real_p[0]:+.10f} ({f32hex(-real_p[0])}) | scipy a1={sos_sc[0,4]:+.10f} ({f32hex(sos_sc[0,4])})")
    print(f"  Real zero:   meas={real_z[0]:+.10f}  (exact -1.0)")
    print(f"  b0_tot:      meas={b_full[0]:.10e} ({f32hex(b_full[0])}) | scipy={sos_sc[0,0]:.10e} ({f32hex(sos_sc[0,0])})")
    print("  Complex poles (sorted by radius) vs scipy:")
    for i, p in enumerate(cplx_p):
        a1m = -2.0 * p.real
        a2m = abs(p) ** 2
        a1s, a2s = sos_sc[i + 1, 4], sos_sc[i + 1, 5]
        print(f"    s{i+1}: a1={a1m:+.10f} ({f32hex(a1m)}) vs scipy {a1s:+.10f} ({f32hex(a1s)}) [diff={a1m-a1s:+.2e}]")
        print(f"        a2={a2m:+.10f} ({f32hex(a2m)}) vs scipy {a2s:+.10f} ({f32hex(a2s)}) [diff={a2m-a2s:+.2e}]")
    print("  Complex zeros (sorted by b1 = -2*Re(z) descending) vs scipy:")
    cplx_z.sort(key=lambda z: -2.0 * z.real, reverse=True)
    for i, z in enumerate(cplx_z):
        b1m = -2.0 * z.real
        b2m = abs(z) ** 2
        b1s = sos_sc[i + 1, 1]
        print(f"    z{i+1}: b1={b1m:+.10f} ({f32hex(b1m)}) b2={b2m:.10f} vs scipy b1={b1s:+.10f} ({f32hex(b1s)}) [diff={b1m-b1s:+.2e}]")

    # Verify Prony reconstruction accuracy against h_p3_2!
    from scipy.signal import lfilter
    h_rec = lfilter(b_full, a_full, np.array([1.0] + [0.0] * (N - 1)))
    snr_rec = 10 * np.log10(np.sum(h_p3_2**2) / np.sum((h_p3_2 - h_rec)**2))
    print(f"\n  Prony f64 reconstruction SNR vs oracle h_p3_2: {snr_rec:.2f} dB (max_abs={np.max(np.abs(h_p3_2 - h_rec)):.3e})")


if __name__ == "__main__":
    main()
