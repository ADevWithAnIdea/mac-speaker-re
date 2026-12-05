import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt, sosfreqz, freqz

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
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


def main():
    # 1. Run impulse at fc=230, p3=4 (Mon=2, bs=1) for N=4096 to capture full impulse response
    N = 4096
    s_imp = array.array("f", [0.0] * (N * 2))
    s_imp[0] = 1.0; s_imp[1] = 1.0
    m2 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    xm = array.array("f", [0.0] * N); xm[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl = run_t3(lib_bq, lp4, xm, 1)
    up = np.zeros(N, dtype=np.float64)
    for k in range(0, N, 6):
        up[k] = float(f32(6.0 * yl[k]))

    # Exact deconvolution in time domain!
    # Since up[0] = 6 * yl[0] != 0 and up is causal, m2 = h_AI * up (exact linear convolution!)
    # Solve lower-triangular Toeplitz system up * h = m2!
    # Wait: up is sparse (nonzero only at multiples of 6!), so h_AI[n] can be deconvolved EXACTLY recursively!
    # m2[n] = sum_{k=0}^{n//6} up[6k] * h[n - 6k]
    # => h[n] = (m2[n] - sum_{k=1}^{n//6} up[6k] * h[n - 6k]) / up[0]
    h_deconv = np.zeros(N, dtype=np.float64)
    u0 = up[0]
    for n in range(N):
        acc = m2[n]
        kmax = n // 6
        for k in range(1, kmax + 1):
            acc -= up[6 * k] * h_deconv[n - 6 * k]
        h_deconv[n] = acc / u0

    # Compare h_deconv against scipy ellip(7, 1.0, 100.0, 1/12)
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    imp_u = np.zeros(N, dtype=np.float64); imp_u[0] = 1.0
    h_sc = sosfilt(sos_sc, imp_u)

    print("=== 1. Deconvolved H_AI impulse response vs scipy ellip(7, 1.0, 100.0, 1/12) ===")
    print(f"  Tail |h_deconv[512:1024]| max = {np.max(np.abs(h_deconv[512:1024])):.3e}, |h_sc[512:1024]| max = {np.max(np.abs(h_sc[512:1024])):.3e}")
    # Check if deconvolution blows up (meaning up[6k] has slight mismatch with oracle's LR4_LP!)
    for idx in [0, 1, 2, 3, 4, 5, 6, 7, 10, 20, 50, 100, 200, 300, 500, 1000]:
        print(f"  n={idx:4d}: deconv={h_deconv[idx]:+.10e}  scipy={h_sc[idx]:+.10e}  diff={h_deconv[idx]-h_sc[idx]:+.3e}")

    # Check if up[6k] has mismatch by ALSO doing it with p3=4, fc=60 and fc=119.65!
    print("\n=== 2. Cross-check deconvolved h_AI across fc=60, 119.65, 230 (if LR4_LP is exact, h_deconv must be IDENTICAL!) ===")
    h_list = {}
    for fc in [60.0, 119.65323638916016, 230.0]:
        m2c = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        lpc = butt_lp_exact(fc, 2) * 2
        ylc = run_t3(lib_bq, lpc, xm, 1)
        upc = np.zeros(N, dtype=np.float64)
        for k in range(0, N, 6):
            upc[k] = float(f32(6.0 * ylc[k]))
        hc = np.zeros(N, dtype=np.float64)
        u0c = upc[0]
        for n in range(512):
            acc = m2c[n]
            for k in range(1, n // 6 + 1):
                acc -= upc[6 * k] * hc[n - 6 * k]
            hc[n] = acc / u0c
        h_list[fc] = hc
        diff_sc = hc[:512] - h_sc[:512]
        snr_sc = 10 * np.log10(np.sum(h_sc[:512]**2) / np.sum(diff_sc**2))
        print(f"  fc={fc:7.2f}: h[0]={hc[0]:.10e} ({f32hex(hc[0])}), h[1]={hc[1]:.10e}, h[6]={hc[6]:.10e}, snr_vs_scipy={snr_sc:.2f} dB, max_diff={np.max(np.abs(diff_sc)):.3e}")

    # Compare h_deconv(fc=60) vs h_deconv(fc=230) directly!
    d_60_230 = h_list[60.0][:512] - h_list[230.0][:512]
    d_120_230 = h_list[119.65323638916016][:512] - h_list[230.0][:512]
    print(f"  ||h(60) - h(230)||_inf  = {np.max(np.abs(d_60_230)):.3e} (SNR = {10*np.log10(np.sum(h_sc[:512]**2)/np.sum(d_60_230**2)):.2f} dB)")
    print(f"  ||h(120) - h(230)||_inf = {np.max(np.abs(d_120_230)):.3e} (SNR = {10*np.log10(np.sum(h_sc[:512]**2)/np.sum(d_120_230**2)):.2f} dB)")

    # 3. Fit exact rational transfer function B(z)/A(z) of order 7/7 to h_deconv[:256] (using Prony / least squares)!
    # Since h[0..255] is CLEAN (no LR4_LP mixing!!), linear prediction on h[8..255] gives EXACT A(z),
    # and B(z) = (A * h)[0..7] gives EXACT B(z)!!
    h = h_list[230.0][:400]
    # Build Toeplitz matrix for h[n] + sum_{k=1}^7 a_k h[n-k] = 0 for n = 8..399
    M = np.zeros((392, 7), dtype=np.float64)
    y = np.zeros(392, dtype=np.float64)
    for idx, n in enumerate(range(8, 400)):
        for k in range(1, 8):
            M[idx, k - 1] = -h[n - k]
        y[idx] = h[n]
    a_fit, res, _, _ = np.linalg.lstsq(M, y, rcond=None)
    A_fit = np.concatenate(([1.0], a_fit))
    B_fit = np.convolve(A_fit, h)[:8]

    # Compare poles and zeros of (B_fit, A_fit) against scipy ellip(7, 1.0, 100.0, 1/12)!
    z_fit = np.roots(B_fit)
    p_fit = np.roots(A_fit)
    b_sc, a_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="ba")
    z_sc = np.roots(b_sc)
    p_sc = np.roots(a_sc)

    print("\n=== 3. Exact 7th-order Rational Fit to Deconvolved h_AI (using h[0..399]) ===")
    print(f"  LP residual RMS = {np.sqrt(np.mean((M @ a_fit - y)**2)):.3e}")
    # Check reconstructed impulse response from (B_fit, A_fit)
    from scipy.signal import lfilter
    h_fit = lfilter(B_fit, A_fit, imp_u[:400])
    print(f"  Fit vs h_deconv[0..399] SNR = {10*np.log10(np.sum(h**2)/np.sum((h - h_fit)**2)):.2f} dB, max_diff = {np.max(np.abs(h - h_fit)):.3e}")

    print("\n  Poles (sorted by angle):")
    pf_s = sorted(p_fit, key=lambda c: abs(np.angle(c)))
    ps_s = sorted(p_sc, key=lambda c: abs(np.angle(c)))
    for i in range(0, 7):
        print(f"    p[{i}]: fit=({pf_s[i].real:+.12f}, {pf_s[i].imag:+.12f}) | sc=({ps_s[i].real:+.12f}, {ps_s[i].imag:+.12f}) | diff={abs(pf_s[i]-ps_s[i]):.3e}")

    print("\n  Zeros (sorted by angle):")
    zf_s = sorted(z_fit, key=lambda c: abs(np.angle(c)))
    zs_s = sorted(z_sc, key=lambda c: abs(np.angle(c)))
    for i in range(0, 7):
        print(f"    z[{i}]: fit=({zf_s[i].real:+.12f}, {zf_s[i].imag:+.12f}) | sc=({zs_s[i].real:+.12f}, {zs_s[i].imag:+.12f}) | diff={abs(zf_s[i]-zs_s[i]):.3e}")

    # Convert fitted poles & zeros into 4 biquad sections (same pairing as sos_sc) and compare coefficients in ULPs!
    print("\n  4 Biquad Sections (fitted vs scipy):")
    # Real pole + zero at -1
    p_real = [p for p in p_fit if abs(p.imag) < 1e-6][0].real
    z_real = [z for z in z_fit if abs(z.imag) < 1e-6][0].real
    p_conj = sorted([p for p in p_fit if p.imag > 1e-6], key=lambda c: np.angle(c))
    z_conj = sorted([z for z in z_fit if z.imag > 1e-6], key=lambda c: np.angle(c))
    # Pair conjugate zeros with conjugate poles in same order as scipy
    # Check scipy sos pairing:
    for si, row in enumerate(sos_sc):
        if si == 0:
            a1f, a2f = -p_real, 0.0
            b1f = -z_real
        else:
            p = p_conj[si - 1]
            # Find closest zero in scipy's row
            target_b1 = row[1] / row[0]
            best_z = min(z_conj, key=lambda z: abs(-2 * z.real - target_b1))
            a1f, a2f = -2.0 * p.real, abs(p) ** 2
            b1f = -2.0 * best_z.real
        b1s = row[1] / row[0]
        a1s, a2s = row[4], row[5]
        print(
            f"    s{si}: b1_fit={b1f:+.10f} (sc={b1s:+.10f}, ulp={ulp_diff(b1f, b1s):+4d}) | "
            f"a1_fit={a1f:+.10f} (sc={a1s:+.10f}, ulp={ulp_diff(a1f, a1s):+4d}) | "
            f"a2_fit={a2f:+.10f} (sc={a2s:+.10f}, ulp={ulp_diff(a2f, a2s):+4d})"
        )

    # Also check passband ripple & stopband attenuation & cutoff of (B_fit, A_fit)!
    w, H_f = freqz(B_fit, A_fit, worN=65536)
    mag_db = 20 * np.log10(np.maximum(np.abs(H_f), 1e-15))
    freqs = w * 48000.0 / (2 * np.pi)
    pb = mag_db[freqs <= 2000.0]
    sb = mag_db[freqs >= 2400.0]
    # Find exact -Rp crossing near 2000 Hz
    idx_2k = np.argmin(np.abs(freqs - 2000.0))
    print(f"\n  Frequency response check:")
    print(f"    DC gain = {np.abs(H_f[0]):.10f} ({mag_db[0]:+.8f} dB)")
    print(f"    Passband [0..2000 Hz]: max={np.max(pb):+.8f} dB, min={np.min(pb):+.8f} dB, ripple={np.max(pb)-np.min(pb):.8f} dB")
    print(f"    At 2000.0 Hz: {mag_db[idx_2k]:+.8f} dB")
    print(f"    Stopband max (>=2400 Hz): {np.max(sb):+.8f} dB")
    # Compare scipy's exact numbers too
    _, H_s = sosfreqz(sos_sc, worN=65536)
    mag_s = 20 * np.log10(np.maximum(np.abs(H_s), 1e-15))
    print(f"    scipy at 2000 Hz: {mag_s[idx_2k]:+.8f} dB, ripple={np.max(mag_s[freqs<=2000])-np.min(mag_s[freqs<=2000]):.8f} dB, sb_max={np.max(mag_s[freqs>=2400]):+.8f} dB")


if __name__ == "__main__":
    main()
