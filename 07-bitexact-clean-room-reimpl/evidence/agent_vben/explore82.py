import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib_bq.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def f32hex(x): return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def main():
    # 1. Check Monitor=2 block-size signature on white noise (N=512, p3=4, fc=230)!
    rng = np.random.default_rng(12345)
    N = 1024
    s = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v

    print("=== 1. Monitor=2 block-size dependence (p3=4, fc=230) ===")
    refs = {}
    for bs in (1, 2, 3, 4, 6, 7, 8, 12, 16, 24, 48, 512):
        refs[bs] = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
    for bs in (1, 2, 3, 4, 6, 7, 8, 12, 16, 24, 48):
        c1 = oracle.compare_f32(refs[1], refs[bs])
        c4 = oracle.compare_f32(refs[4], refs[bs])
        c512 = oracle.compare_f32(refs[512], refs[bs])
        print(f"  bs={bs:3d}: vs bs=1 exact={str(c1['exact']):5s} ulp={c1['max_ulp']:4d} | vs bs=4 exact={str(c4['exact']):5s} ulp={c4['max_ulp']:4d} | vs bs=512 exact={str(c512['exact']):5s} ulp={c512['max_ulp']:4d}")

    # 2. Check LR_LP(48k) engine: bs=1 vs bs=2!
    #    Notice: t3 changes at bs=4 and bs=8 (bs=1,2,3 are IDENTICAL for t3!).
    #    vDSP_biquadm changes at bs=2 (bs=1 vs bs=2 DIFFER for vDSP_biquadm!).
    #    SO if bs=1 == bs=2 == bs=3, then LR_LP(48k) ALSO uses t3 (NOT vDSP_biquadm!)!

    # 3. Fit exact H_AI (7th-order Elliptic LP) SOS coefficients from Monitor=2 on impulse (bs=1)!
    print("\n=== 2. Fit exact H_AI (7th-order Elliptic LP) SOS coefficients ===")
    N_i = 2048
    im = array.array("f", [0.0] * (N_i * 2)); im[0] = 1.0; im[1] = 1.0
    m2_bs1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    # Compute exact y_8k using BOTH t3 and biquadm for LR4_LP!
    lp4 = butt_lp_exact(230.0, 2) * 2
    xm_i = array.array("f", [1.0] + [0.0] * (N_i - 1))
    y_lp_t3 = run_t3(lib_bq, lp4, xm_i, 1)
    y_lp_bq = run_bqm(lib_bq, lp4, xm_i, 1)
    print(f"  LR4_LP bs=1: t3 vs biquadm -> {oracle.compare_f32(y_lp_t3, y_lp_bq)}")

    # Prepare upsampled y_8k
    up = array.array("f", [0.0] * N_i)
    for k in range(0, N_i, 6):
        up[k] = f32(6.0 * y_lp_t3[k])

    # Starting point: scipy.signal.ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output='sos')
    sos_sc = ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output="sos")
    print("\n  scipy.signal.ellip(7, 1.0, 100.0, 2000/24000, output='sos'):")
    for idx, row in enumerate(sos_sc):
        print(f"    s{idx}: b=[{row[0]:.10f}, {row[1]:.10f}, {row[2]:.10f}]  a=[1, {row[4]:.10f}, {row[5]:.10f}]")

    # Test ALL 24 permutations of scipy ellip SOS (and check overall gain + 1st-order section)!
    from itertools import permutations
    sos_list = [(float(r[0]), float(r[1]), float(r[2]), float(r[4]), float(r[5])) for r in sos_sc]
    best_p = (-1e9, None)
    for perm in permutations(range(4)):
        cand = [sos_list[i] for i in perm]
        pred = run_t3(lib_bq, cand, up, 1)
        c = oracle.compare_f32(array.array("f", m2_bs1), pred)
        if c["snr_db"] > best_p[0]:
            best_p = (c["snr_db"], perm, c)
    print(f"\n  Best scipy ellip(7,1,100,2000/24000) perm={best_p[1]}: SNR={best_p[0]:.2f} dB, max_ulp={best_p[2]['max_ulp']}")

    # Now optimize the 3 design params (Rp, Rs, fp) FIRST to see if exact ellip params differ slightly!
    def eval_ellip_params(p):
        rp, rs, fp = p
        sos = ellip(7, rp, rs, fp / 24000.0, output="sos")
        sl = [(float(r[0]), float(r[1]), float(r[2]), float(r[4]), float(r[5])) for r in sos]
        pred = np.array(run_t3(lib_bq, [sl[i] for i in best_p[1]], up, 1), dtype=np.float64)
        return m2_bs1 - pred

    res_p = least_squares(eval_ellip_params, [1.0, 100.0, 2000.0], diff_step=1e-5, xtol=1e-12, ftol=1e-12)
    rp_f, rs_f, fp_f = res_p.x
    snr_opt = 10 * np.log10(np.sum(m2_bs1**2) / np.sum(res_p.fun**2))
    print(f"  Optimized (Rp, Rs, fp) = ({rp_f:.8f}, {rs_f:.8f}, {fp_f:.8f}): SNR = {snr_opt:.2f} dB")

    # Now optimize ALL free SOS parameters (in double, via scipy.signal.sosfilt) to recover exact poles & zeros to 8 digits!
    from scipy.signal import sosfilt
    # Parameterize 4 sections:
    #   s0 (1st order): b0*(1 + z^-1) / (1 + a1*z^-1) -> (g_tot, a1_0)
    #   s1,s2,s3 (2nd order): (1 + b1_i*z^-1 + z^-2) / (1 + a1_i*z^-1 + a2_i*z^-2) -> (b1_i, a1_i, a2_i)
    # Wait: normalize each section's b0 so only 1 overall gain g + (a1_0) + 3*(b1, a1, a2) = 11 params!
    # Normalize sos_sc:
    g0 = 1.0
    p0 = [0.0]
    for idx in range(4):
        b0, b1, b2, _, a1, a2 = sos_sc[idx]
        g0 *= b0
        if idx == 0:
            p0.append(a1)  # b = [1, 1, 0], a = [1, a1, 0]
        else:
            p0.extend([b1 / b0, a1, a2])
    p0[0] = g0

    up_f64 = np.array(up, dtype=np.float64)
    def unpack_sos(p):
        sos = np.zeros((4, 6), dtype=np.float64)
        sos[0] = [p[0], p[0], 0.0, 1.0, p[1], 0.0]
        for i in range(3):
            b1, a1, a2 = p[2 + 3*i : 5 + 3*i]
            sos[i + 1] = [1.0, b1, 1.0, 1.0, a1, a2]
        return sos

    res_sos = least_squares(lambda p: m2_bs1 - sosfilt(unpack_sos(p), up_f64), p0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    snr_sos = 10 * np.log10(np.sum(m2_bs1**2) / np.sum(res_sos.fun**2))
    print(f"\n  Free 11-param Elliptic SOS fit (f64 sosfilt): SNR = {snr_sos:.2f} dB")
    sos_fit = unpack_sos(res_sos.x)
    print("  Comparison (fitted vs scipy ellip(7, 1, 100, 2000/24000)):")
    print(f"    g_tot: fit={res_sos.x[0]:.10e}  scipy={p0[0]:.10e}  rel={(res_sos.x[0]-p0[0])/p0[0]:+.3e}")
    print(f"    s0 a1: fit={res_sos.x[1]:+.10f}  scipy={p0[1]:+.10f}  diff={res_sos.x[1]-p0[1]:+.3e}")
    for i in range(3):
        b1f, a1f, a2f = res_sos.x[2+3*i:5+3*i]
        b1s, a1s, a2s = p0[2+3*i:5+3*i]
        print(f"    s{i+1} b1: fit={b1f:+.10f}  scipy={b1s:+.10f}  diff={b1f-b1s:+.3e}")
        print(f"    s{i+1} a1: fit={a1f:+.10f}  scipy={a1s:+.10f}  diff={a1f-a1s:+.3e}")
        print(f"    s{i+1} a2: fit={a2f:+.10f}  scipy={a2s:+.10f}  diff={a2f-a2s:+.3e}")


if __name__ == "__main__":
    main()
