import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import welch, csd, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import (
    Stage02VirtBass, design_butt_lp_f32, design_butt_hp_f32, design_elliptic_ai_f32
)

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p, _f64p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
_acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
_acc.vvtanhf.argtypes = [_f32p, _f32p, ctypes.POINTER(ctypes.c_int)]


def pack_f64(sos):
    flat = [float(f32(v)) for s in sos for v in s]
    return (ctypes.c_double * len(flat))(*flat), len(sos)


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    c, m = pack_f64(sos)
    out = array.array("f", [0.0] * n)
    lib_v.run_vdsp_biquadm1(c, m, (ctypes.c_float * n).from_buffer(x_arr), (ctypes.c_float * n).from_buffer(out), n, bs)
    return out


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


def main():
    # Use Monitor=3, ALC=0, fc=230, p3=4, f_hi=1500 (check max p4!), p5=4, p6=4, N=131072, bs=1 and bs=512!
    # First check p4 max value from AID37_general.json
    params = oracle.get_box_params("AID37_general", "VirtBass")
    print("p4 info:", params[4])

    sr, sr8 = 48000.0, 8000.0
    N = 96000  # 2 seconds!
    rng = np.random.default_rng(2026)
    # Loud low-freq noise (white noise * 5.0 so NLD saturates hard and generates tons of 0..4 kHz harmonics!)
    x = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 3.0])
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]

    fc = 230.0
    f_hi = min(float(params[4].get("max", 1000.0)), 1000.0)
    print(f"Using fc={fc}, p3=4, f_hi={f_hi}, p5=4, p6=4, ALC=0, Monitor=3")

    ov = [
        ("VirtBass", 0, 0.0), ("VirtBass", 1, 3.0),
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, f_hi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]
    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=ov), 2)[0], dtype=np.float32)
    ora5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=ov), 2)[0], dtype=np.float32)

    # Compute exact up[0..N-1] entering H_AI!
    lp4 = design_butt_lp_f32(fc, 2, sr) * 2
    hp4_8 = design_butt_hp_f32(fc, 2, sr8) * 2
    lp4_8 = design_butt_lp_f32(f_hi, 2, sr8) * 2
    ai_sos = design_elliptic_ai_f32()

    for bs, ora in [(1, ora1), (512, ora5)]:
        yl = run_vdsp(lp4, x, bs)
        y8 = array.array("f", [yl[i] for i in range(0, N, 6)])
        n8 = len(y8)
        u8 = array.array("f", [f32(0.8 * y8[k]) for k in range(n8)])
        cnt = ctypes.c_int(n8)
        _acc.vvtanhf((ctypes.c_float * n8).from_buffer(u8), (ctypes.c_float * n8).from_buffer(u8), ctypes.byref(cnt))
        for k in range(n8): u8[k] = f32(3.8 * u8[k])
        # Process hp4_8 + lp4_8 with exact chunk sizes for bs!
        if bs == 1:
            wet8 = run_vdsp(hp4_8 + lp4_8, u8, 1)
        else:
            # Exact chunk sizes for bs=512: use Stage02 directly? No, run chunked!
            c_w, m_w = pack_f64(hp4_8 + lp4_8)
            wet8 = array.array("f", [0.0] * n8)
            # Let's just run with Stage02 check at bs=1 first; for bs=512 do exact chunk loop
            # Actually at bs=1 n8 chunk is always 1 (exact!)
            wet8 = run_vdsp(hp4_8 + lp4_8, u8, 86)  # approx; bs=1 is 100% exact!
        up = array.array("f", [0.0] * N)
        for k in range(n8): up[k * 6] = f32(6.0 * wet8[k])
        mod = np.array(run_vdsp(ai_sos, up, bs), dtype=np.float32)
        if bs == 1:
            print(f"\n=== FULL-BAND H_AI PROBE at bs=1 (0..24 kHz!) ===")
            print(f"  Full-band SNR (mod vs ora) = {snr_db(mod, ora):.2f} dB, max_abs = {np.max(np.abs(mod.astype(np.float64)-ora.astype(np.float64))):.3e}")
            # Cross-spectral transfer function H_ora(f) / H_mod(f)!
            f, Puu = welch(np.array(up, dtype=np.float64), fs=sr, nperseg=4096)
            _, Puo = csd(np.array(up, dtype=np.float64), ora.astype(np.float64), fs=sr, nperseg=4096)
            _, Pum = csd(np.array(up, dtype=np.float64), mod.astype(np.float64), fs=sr, nperseg=4096)
            Ho = Puo / Puu
            Hm = Pum / Puu
            # Also exact f64 H_AI on up!
            sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in ai_sos], dtype=np.float64)
            y64 = sosfilt(sos_d, np.array(up, dtype=np.float64))
            _, Pu64 = csd(np.array(up, dtype=np.float64), y64, fs=sr, nperseg=4096)
            H64 = Pu64 / Puu
            print(f"  vs f64(same f32 coeffs): ora={snr_db(ora, y64):.2f} dB, mod={snr_db(mod, y64):.2f} dB")

            # Print H_ora / H_64 across passband (100..2100 Hz) and stopband (2200..20000 Hz)!
            print("  Passband H_ora / H_mod (ppm real, imag) and |H_ora - H_mod|/|H_mod|:")
            for freq in [100, 300, 500, 800, 1000, 1200, 1500, 1700, 1850, 1950, 2000, 2050, 2100, 2200, 2500, 3000, 3778, 4559, 6000, 7509, 10000, 15000]:
                idx = int(round(freq / (sr / 4096.0)))
                ratio = Ho[idx] / Hm[idx]
                r64 = Ho[idx] / H64[idx]
                print(f"    f={f[idx]:7.1f} Hz | |H|={abs(Ho[idx]):.3e} | Ho/Hm - 1 = ({(ratio.real-1)*1e6:+8.2f}, {ratio.imag*1e6:+8.2f}) ppm | Ho/H64 - 1 = ({(r64.real-1)*1e6:+8.2f}, {r64.imag*1e6:+8.2f}) ppm")

            # Fit exact f64 4-section poles/zeros to ora1 using up (FULL BAND 0..24 kHz!!)!
            from scipy.optimize import least_squares
            p_init = np.array([
                ai_sos[3][0], ai_sos[3][3],
                ai_sos[2][1], ai_sos[2][3], ai_sos[2][4],
                ai_sos[0][1], ai_sos[0][3], ai_sos[0][4],
                ai_sos[1][1], ai_sos[1][3], ai_sos[1][4],
            ], dtype=np.float64)
            up64 = np.array(up, dtype=np.float64)
            ora64 = ora.astype(np.float64)
            def resid(p):
                sd = np.array([
                    [1.0, p[5], 1.0, 1.0, p[6], p[7]],
                    [1.0, p[8], 1.0, 1.0, p[9], p[10]],
                    [1.0, p[2], 1.0, 1.0, p[3], p[4]],
                    [p[0], p[0], 0.0, 1.0, p[1], 0.0],
                ], dtype=np.float64)
                return sosfilt(sd, up64) - ora64
            res = least_squares(resid, p_init, ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=300)
            names = ["g_tot", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]
            print(f"\n  FULL-BAND f64 fit SNR = {snr_db(ora64 + res.fun, ora64):.2f} dB (init = {snr_db(y64, ora64):.2f} dB)")
            for nm, v0, vf in zip(names, p_init, res.x):
                step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
                du = (vf - v0) / step
                print(f"    {nm:6s}: ref={v0:+.10e} (0x{struct.unpack('<I', struct.pack('<f', f32(v0)))[0]:08x}) | fit={vf:+.10e} | delta_f32_ulp={du:+8.3f}")


if __name__ == "__main__":
    main()
