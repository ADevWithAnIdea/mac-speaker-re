import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt, sosfreqz, freqz, lfilter
from scipy.optimize import least_squares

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
    rng = np.random.default_rng(777)
    N = 8192
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl = run_t3(lib_bq, lp4, xm, 1)
    up = np.zeros(N, dtype=np.float64)
    for k in range(0, N, 6):
        up[k] = float(f32(6.0 * yl[k]))

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    y_sc = sosfilt(sos_sc, up)
    print(f"Baseline scipy f64 on white noise (N={N}): SNR = {10*np.log10(np.sum(m2**2)/np.sum((m2-y_sc)**2)):.2f} dB, max_err = {np.max(np.abs(m2-y_sc)):.3e}")

    # 1. Fit (g, b1_0, a1_0, b1_1, a1_1, a2_1, b1_2, a1_2, a2_2, b1_3, a1_3, a2_3) via exact nonlinear least squares!
    # Also allow b2_0 != 0? No, let's check both 7th-order (11 free params + g = 12) and full 15 params!
    p0 = np.array([
        sos_sc[0, 0], sos_sc[0, 1] / sos_sc[0, 0], sos_sc[0, 4],
        sos_sc[1, 1], sos_sc[1, 4], sos_sc[1, 5],
        sos_sc[2, 1], sos_sc[2, 4], sos_sc[2, 5],
        sos_sc[3, 1], sos_sc[3, 4], sos_sc[3, 5],
    ], dtype=np.float64)

    def pack_sos(p):
        sos = np.zeros((4, 6), dtype=np.float64)
        sos[0] = [p[0], p[0] * p[1], 0.0, 1.0, p[2], 0.0]
        sos[1] = [1.0, p[3], 1.0, 1.0, p[4], p[5]]
        sos[2] = [1.0, p[6], 1.0, 1.0, p[7], p[8]]
        sos[3] = [1.0, p[9], 1.0, 1.0, p[10], p[11]]
        return sos

    def resid(p):
        return sosfilt(pack_sos(p), up) - m2

    res = least_squares(resid, p0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    p_opt = res.x
    sos_opt = pack_sos(p_opt)
    y_opt = sosfilt(sos_opt, up)
    print(f"Fitted 7th-order f64 on white noise (N={N}): SNR = {10*np.log10(np.sum(m2**2)/np.sum((m2-y_opt)**2)):.2f} dB, max_err = {np.max(np.abs(m2-y_opt)):.3e}")

    print("\n=== Fitted 7th-order SOS vs scipy ellip(7, 1.0, 100.0, 1/12) ===")
    print(f"  g_tot: fit={p_opt[0]:.12e} ({f32hex(p_opt[0])}) | sc={p0[0]:.12e} ({f32hex(p0[0])}) | ulp={ulp_diff(p_opt[0], p0[0]):+4d} | rel={(p_opt[0]-p0[0])/p0[0]*1e6:+.4f} ppm")
    names = ["s0.b1", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]
    for i, nm in enumerate(names, start=1):
        print(f"  {nm:6s}: fit={p_opt[i]:+.12f} ({f32hex(p_opt[i])}) | sc={p0[i]:+.12f} ({f32hex(p0[i])}) | ulp={ulp_diff(p_opt[i], p0[i]):+5d} | diff={p_opt[i]-p0[i]:+.3e}")

    # 2. Check frequency response of sos_opt: Rp, Rs, fp!
    w, H_opt = sosfreqz(sos_opt, worN=131072)
    freqs = w * 48000.0 / (2 * np.pi)
    mag = 20 * np.log10(np.maximum(np.abs(H_opt), 1e-15))
    pb = mag[freqs <= 2000.0]
    sb = mag[freqs >= 2400.0]
    # Find where mag crosses -Rp near 2000 Hz
    rp_est = np.max(pb) - np.min(pb)
    # Also fit (Rp, Rs, fp) directly with scipy.signal.ellip!
    def resid_ell(q):
        rp, rs, fp = q
        s = ellip(7, rp, rs, fp / 24000.0, output="sos")
        return sosfilt(s, up) - m2

    res_ell = least_squares(resid_ell, [1.0, 100.0, 2000.0], method="lm", xtol=1e-13, ftol=1e-13)
    rp_e, rs_e, fp_e = res_ell.x
    y_ell = sosfilt(ellip(7, rp_e, rs_e, fp_e / 24000.0, output="sos"), up)
    print(f"\n=== Direct (Rp, Rs, fp) fit to scipy.signal.ellip ===")
    print(f"  Rp = {rp_e:.10f} dB (delta = {rp_e - 1.0:+.3e})")
    print(f"  Rs = {rs_e:.10f} dB (delta = {rs_e - 100.0:+.3e})")
    print(f"  fp = {fp_e:.10f} Hz (delta = {fp_e - 2000.0:+.3e})")
    print(f"  SNR = {10*np.log10(np.sum(m2**2)/np.sum((m2-y_ell)**2)):.2f} dB, max_err = {np.max(np.abs(m2-y_ell)):.3e}")

    # 3. Also test fitting (g, Rp, Rs, fp) with an extra gain factor!
    def resid_ell_g(q):
        g, rp, rs, fp = q
        s = ellip(7, rp, rs, fp / 24000.0, output="sos")
        return g * sosfilt(s, up) - m2

    res_eg = least_squares(resid_ell_g, [1.0, 1.0, 100.0, 2000.0], method="lm", xtol=1e-13, ftol=1e-13)
    g_e, rp_e2, rs_e2, fp_e2 = res_eg.x
    y_eg = g_e * sosfilt(ellip(7, rp_e2, rs_e2, fp_e2 / 24000.0, output="sos"), up)
    print(f"\n=== Direct (g, Rp, Rs, fp) fit ===")
    print(f"  g  = {g_e:.10f} ({(g_e-1)*1e6:+.4f} ppm)")
    print(f"  Rp = {rp_e2:.10f} dB")
    print(f"  Rs = {rs_e2:.10f} dB")
    print(f"  fp = {fp_e2:.10f} Hz")
    print(f"  SNR = {10*np.log10(np.sum(m2**2)/np.sum((m2-y_eg)**2)):.2f} dB, max_err = {np.max(np.abs(m2-y_eg)):.3e}")

    # 4. Test the fitted SOS quantized to float32 in run_t3 (bs=1, 4, 512) on m2!
    # Also test on an INDEPENDENT impulse!
    sos_f32_opt = [
        (f32(sos_opt[0, 0]), f32(sos_opt[0, 1]), f32(0.0), f32(sos_opt[0, 4]), f32(0.0)),
        (f32(1.0), f32(sos_opt[1, 1]), f32(1.0), f32(sos_opt[1, 4]), f32(sos_opt[1, 5])),
        (f32(1.0), f32(sos_opt[2, 1]), f32(1.0), f32(sos_opt[2, 4]), f32(sos_opt[2, 5])),
        (f32(1.0), f32(sos_opt[3, 1]), f32(1.0), f32(sos_opt[3, 4]), f32(sos_opt[3, 5])),
    ]
    up_arr = array.array("f", [f32(v) for v in up])
    m2_arr = array.array("f", [f32(v) for v in m2])
    print("\n=== Fitted SOS quantized to f32 in run_t3 (bs=1) on same white noise ===")
    for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (3, 1, 2, 0)]:
        cand = [sos_f32_opt[i] for i in perm]
        q = run_t3(lib_bq, cand, up_arr, 1)
        st = oracle.compare_f32(m2_arr, q)
        print(f"  perm={perm}: snr={st['snr_db']:.2f} dB, max_abs={st['max_abs']:.3e}, max_ulp={st['max_ulp']}")

    # Wait: ALSO check if sos_opt predicts an INDEPENDENT signal (fc=119.65, p3=4, white noise)!
    m2_120 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 119.65323638916016), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    lp_120 = butt_lp_exact(119.65323638916016, 2) * 2
    yl_120 = run_t3(lib_bq, lp_120, xm, 1)
    up_120 = np.zeros(N, dtype=np.float64)
    for k in range(0, N, 6):
        up_120[k] = float(f32(6.0 * yl_120[k]))
    y_sc_120 = sosfilt(sos_sc, up_120)
    y_opt_120 = sosfilt(sos_opt, up_120)
    m2_120_np = np.array(m2_120, dtype=np.float64)
    print(f"\n=== Cross-validation on fc=119.65 (p3=4, white noise, N={N}) ===")
    print(f"  scipy f64: SNR = {10*np.log10(np.sum(m2_120_np**2)/np.sum((m2_120_np-y_sc_120)**2)):.2f} dB, max_err = {np.max(np.abs(m2_120_np-y_sc_120)):.3e}")
    print(f"  opt   f64: SNR = {10*np.log10(np.sum(m2_120_np**2)/np.sum((m2_120_np-y_opt_120)**2)):.2f} dB, max_err = {np.max(np.abs(m2_120_np-y_opt_120)):.3e}")


if __name__ == "__main__":
    main()
