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


def make_exact_annihilator(fc=230.0, scale=16384.0, N=512):
    """Build exact float32 x[0..N-1] so LR4_LP(fc, bs=1) produces y_LP[n] == 0.0f for n >= 5 (or tiny)!"""
    lp4 = design_butt_lp_f32(fc, 2, 48000.0) * 2
    b0, b1, b2, a1, a2 = lp4[0]
    # Note: in LR4_LP, each section has (b0, 2*b0, b0, a1, a2).
    # First compute exact double polynomial (1 + a1 z^-1 + a2 z^-2)^2
    poly = np.polymul([1.0, float(a1), float(a2)], [1.0, float(a1), float(a2)])
    x = [f32(scale * c) for c in poly] + [0.0] * (N - 5)

    # Iteratively cancel any residual y_LP[n] for n >= 5 by adding feedback x[n] = -y_LP[n] / b0^2?
    # Wait: adding dx at n=5 adds dx*b0^2 at n=5, 4*dx*b0^2 at n=6... better: cancel using 5-tap annihilator at n=5,6,...!
    # Even simpler: compute exact y_LP[0..N-1] with scalar TDF-II, and for k=5..N-1,
    # if we only need y_LP[6], y_LP[12], y_LP[18], ... == 0, we can cancel y_LP[6m] directly by adding
    # -y_LP[6m] / (b0^2) * delta[n - 6m] (or 5-tap annihilator at 6m)!
    # Let's do 3 passes of 5-tap annihilator cancellation at every n >= 5 where y_LP[n] != 0!
    for _ in range(3):
        yl = run_vdsp(lp4, array.array("f", x), 1)
        b02 = float(b0) * float(b0)
        for m in range(1, N // 6):
            idx = 6 * m
            if yl[idx] != 0.0:
                c_fix = -float(yl[idx]) / b02
                for j, p in enumerate(poly):
                    if idx + j < N:
                        x[idx + j] = f32(x[idx + j] + c_fix * p)
    yl = np.array(run_vdsp(lp4, array.array("f", x), 1), dtype=np.float32)
    return array.array("f", x), yl


def main():
    N = 512
    # Average pure H_AI impulse response over 32 random scales in [8192, 16384]!
    rng = np.random.default_rng(31415)
    scales = [float(f32(v)) for v in rng.uniform(8192.0, 16384.0, 32)]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    sos_ref = [
        (1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
        (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
        (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
        (f32(g_tot), f32(g_tot), 0.0, f32(sd[0][3]), 0.0),
    ]
    sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos_ref], dtype=np.float64)
    imp = np.zeros(N, dtype=np.float64); imp[0] = 1.0
    h_ref64 = sosfilt(sos_d, imp)

    h_ora_list = []
    h_mod_list = []
    max_leak = 0.0
    for idx_s, sc in enumerate(scales):
        x, yl = make_exact_annihilator(230.0, sc, N)
        leak = float(np.max(np.abs(yl[6::6])) / abs(yl[0]))
        max_leak = max(max_leak, leak)
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float32)
        up = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up[i] = f32(6.0 * float(yl[i]))
        mod = np.array(run_vdsp(sos_ref, up, 1), dtype=np.float32)
        denom = 6.0 * float(yl[0])
        h_ora_list.append(ora.astype(np.float64) / denom)
        h_mod_list.append(mod.astype(np.float64) / denom)
        if idx_s == 0:
            print(f"Sample 0: yl[0]={yl[0]:.8e}, max leak |yl[6::6]|/|yl[0]| = {leak:.3e}")
            print(f"Sample 0: mod vs ora SNR = {snr_db(mod, ora):.2f} dB, ora vs ref64 = {snr_db(ora.astype(np.float64)/denom, h_ref64):.2f} dB, mod vs ref64 = {snr_db(mod.astype(np.float64)/denom, h_ref64):.2f} dB")
            print("Sample 0 first 20 ULP diffs (mod - ora):", [ulp_diff(mod[k], ora[k]) for k in range(20)])

    print(f"\nMax leak across 32 scales: {max_leak:.3e}")
    h_ora = np.mean(h_ora_list, axis=0)
    h_mod = np.mean(h_mod_list, axis=0)
    print(f"32-avg: h_ora vs h_ref64 SNR = {snr_db(h_ora, h_ref64):.2f} dB")
    print(f"32-avg: h_mod vs h_ref64 SNR = {snr_db(h_mod, h_ref64):.2f} dB")
    print(f"32-avg: h_ora vs h_mod   SNR = {snr_db(h_ora, h_mod):.2f} dB")

    # Fit ALL 11 parameters of H_AI to BOTH h_ora (32-avg!) AND h_mod (control!)!
    p_init = np.array([
        f32(g_tot), f32(sd[0][3]),
        f32(sd[1][1]/sd[1][0]), f32(sd[1][3]), f32(sd[1][4]),
        f32(sd[2][1]/sd[2][0]), f32(sd[2][3]), f32(sd[2][4]),
        f32(sd[3][1]/sd[3][0]), f32(sd[3][3]), f32(sd[3][4]),
    ], dtype=np.float64)
    names = ["g_tot", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]

    for label, target in [("CONTROL h_mod (32-avg)", h_mod), ("ORACLE  h_ora (32-avg)", h_ora)]:
        def resid(p):
            s_np = np.array([
                [1.0, p[5], 1.0, 1.0, p[6], p[7]],
                [1.0, p[8], 1.0, 1.0, p[9], p[10]],
                [1.0, p[2], 1.0, 1.0, p[3], p[4]],
                [p[0], p[0], 0.0, 1.0, p[1], 0.0],
            ], dtype=np.float64)
            return (sosfilt(s_np, imp) - target) * 1e6
        res = least_squares(resid, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=1500)
        print(f"\n=== {label}: fit SNR = {snr_db(target + res.fun*1e-6, target):.2f} dB (init = {snr_db(h_ref64, target):.2f} dB) ===")
        for nm, v0, vf in zip(names, p_init, res.x):
            step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
            du = (vf - v0) / step
            print(f"  {nm:6s}: ref={f32hex(v0)} | fit={f32hex(vf)} | delta_f32_ulp={du:+9.3f}")

    # Also compare FFT notches of h_ora vs h_mod vs h_ref64!
    Fo = np.fft.rfft(h_ora)
    Fm = np.fft.rfft(h_mod)
    F64 = np.fft.rfft(h_ref64)
    freqs = np.fft.rfftfreq(N, 1.0 / 48000.0)
    print("\n=== 32-avg Pure Impulse Transfer Function at key frequencies ===")
    for f_tgt in [0, 500, 1000, 1500, 1950, 2000, 2200, 3000, 3778, 4100, 4559, 5500, 7509, 10000, 15000, 20000]:
        idx = int(round(f_tgt / (48000.0 / N)))
        ro = Fo[idx] / F64[idx]
        rm = Fm[idx] / F64[idx]
        print(f"  f={freqs[idx]:7.1f} Hz | |F64|={abs(F64[idx]):.3e} | Ora/F64-1=({(ro.real-1)*1e6:+8.1f},{ro.imag*1e6:+8.1f})ppm | Mod/F64-1=({(rm.real-1)*1e6:+8.1f},{rm.imag*1e6:+8.1f})ppm")


if __name__ == "__main__":
    main()
