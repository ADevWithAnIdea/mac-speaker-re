import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt
from scipy.optimize import least_squares

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff
from polish93_hai_fullband_tf import run_vdsp, snr_db


def main():
    # Construct 5-sample FIR annihilator for LR4_LP(230 Hz, p3=4):
    # A(z) = (1 + a1*z^-1 + a2*z^-2)^2
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    b0, _, _, a1, a2 = lp4[0]
    poly = np.polymul([1.0, float(a1), float(a2)], [1.0, float(a1), float(a2)])
    # Scale by 10000.0 so y_LP[0] = 10000 * b0^2 ~ 5e-4 (nice large amplitude!)
    scale = 16384.0  # exact power of 2!
    N = 1024
    x = array.array("f", [0.0] * N)
    for i, c in enumerate(poly):
        x[i] = f32(scale * c)

    # Check y_LP[0..24] at bs=1!
    yl1 = np.array(run_vdsp(lp4, x, 1), dtype=np.float32)
    print("=== 1. Check LR4_LP(230) response to 5-sample annihilator x[0..4] (bs=1) ===")
    print("  yl[0..5] :", [float(yl1[i]) for i in range(6)])
    print("  yl[6,12,18,24,30] (MUST be ~0!):", [float(yl1[i]) for i in range(6, 36, 6)])
    print(f"  max |yl[6::6]| / |yl[0]| = {np.max(np.abs(yl1[6::6])) / abs(yl1[0]):.3e}")

    # EVEN BETTER: Use exact float32 inverse for x[5..N-1] (0! Wait: yl1[6::6] is float32 rounding residual of LR4_LP!)
    # Let's check how small max |yl1[6::6]| / |yl1[0]| is!
    # Also run Oracle Monitor=2 at bs=1, 4, 8!
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]

    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float32)
    ora4 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float32)
    ora8 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=8, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float32)

    # Pure up[0..N-1] from yl1 (including any tiny yl1[6::6] residual!)
    up1 = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up1[i] = f32(6.0 * float(yl1[i]))

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    sos_ref = [
        (1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
        (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
        (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
        (f32(g_tot), f32(g_tot), 0.0, f32(sd[0][3]), 0.0),
    ]
    mod1 = np.array(run_vdsp(sos_ref, up1, 1), dtype=np.float32)
    sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos_ref], dtype=np.float64)
    y64 = sosfilt(sos_d, np.array(up1, dtype=np.float64))

    print(f"\n=== 2. Pure H_AI impulse response comparison (N={N}, bs=1) ===")
    print(f"  mod1 vs ora1 SNR = {snr_db(mod1, ora1):.2f} dB, max_abs = {np.max(np.abs(mod1.astype(np.float64)-ora1.astype(np.float64))):.3e}")
    print(f"  ora1 vs y64  SNR = {snr_db(ora1, y64):.2f} dB")
    print(f"  mod1 vs y64  SNR = {snr_db(mod1, y64):.2f} dB")
    print(f"  ora4 vs ora1 SNR = {snr_db(ora4, ora1):.2f} dB")
    print(f"  ora8 vs ora1 SNR = {snr_db(ora8, ora1):.2f} dB")

    # 3. FIT ALL 11 PARAMETERS OF H_AI DIRECTLY TO PURE H_AI IMPULSE RESPONSE ora1[0..1023]!!
    # Now EVERY SINGLE POLE AND ZERO (0..24 kHz!) IS AT FULL SCALE!!
    print("\n=== 3. High-precision f64 fit of H_AI to PURE impulse response ora1[0..1023] (bs=1) ===")
    p_init = np.array([
        f32(g_tot), f32(sd[0][3]),
        f32(sd[1][1]/sd[1][0]), f32(sd[1][3]), f32(sd[1][4]),
        f32(sd[2][1]/sd[2][0]), f32(sd[2][3]), f32(sd[2][4]),
        f32(sd[3][1]/sd[3][0]), f32(sd[3][3]), f32(sd[3][4]),
    ], dtype=np.float64)
    up64 = np.array(up1, dtype=np.float64)
    ora64 = ora1.astype(np.float64)

    def resid(p):
        s_np = np.array([
            [1.0, p[5], 1.0, 1.0, p[6], p[7]],
            [1.0, p[8], 1.0, 1.0, p[9], p[10]],
            [1.0, p[2], 1.0, 1.0, p[3], p[4]],
            [p[0], p[0], 0.0, 1.0, p[1], 0.0],
        ], dtype=np.float64)
        return (sosfilt(s_np, up64) - ora64) * 1e6

    res = least_squares(resid, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=1000)
    names = ["g_tot", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]
    print(f"  f64 fit SNR = {snr_db(ora64 + res.fun * 1e-6, ora64):.2f} dB (init = {snr_db(y64, ora64):.2f} dB)")
    for nm, v0, vf in zip(names, p_init, res.x):
        step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
        du = (vf - v0) / step
        print(f"    {nm:6s}: ref={v0:+.10e} ({f32hex(v0)}) | fit={vf:+.10e} ({f32hex(vf)}) | delta_f32_ulp={du:+8.3f}")

    # 4. ALSO check FFT magnitude at the 3 stopband notches (3778, 4559, 7509 Hz) and passband (0..2200 Hz)!
    Ho = np.fft.rfft(ora64) / (np.fft.rfft(up64) + 1e-30)
    H64 = np.fft.rfft(y64) / (np.fft.rfft(up64) + 1e-30)
    freqs = np.fft.rfftfreq(N, 1.0 / 48000.0)
    print("\n=== 4. Exact Complex Transfer Function H_ora(f) / H_64(f) across 0..24 kHz! ===")
    for f_tgt in [0, 500, 1000, 1500, 1800, 1950, 2000, 2050, 2200, 2500, 3000, 3500, 3778, 4100, 4559, 5500, 7509, 10000, 15000, 20000]:
        idx = int(round(f_tgt / (48000.0 / N)))
        r = Ho[idx] / H64[idx]
        print(f"  f={freqs[idx]:7.1f} Hz | |Ho|={abs(Ho[idx]):.4e} |H64|={abs(H64[idx]):.4e} | Ho/H64 - 1 = ({(r.real-1)*1e6:+9.2f}, {r.imag*1e6:+9.2f}) ppm")


if __name__ == "__main__":
    main()
