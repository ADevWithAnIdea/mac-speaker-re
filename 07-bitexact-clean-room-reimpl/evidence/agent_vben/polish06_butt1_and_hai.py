import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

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
    # =========================================================================
    # PART 1: Nail 1st-order Butterworth LP/HP/AP formula to 0 ULP across ALL freqs!
    # =========================================================================
    print("=== PART 1: Exact 1st-order Butterworth LP (b0, a1) across 5 freqs (p3=6) ===")
    im = array.array("f", [0.0] * 128); im[0] = 1.0; im[1] = 1.0
    h0_ref = struct.unpack("<f", struct.pack("<I", 0x37ACE4E5))[0]

    for fc in (60.0, 100.0, 119.65323638916016, 150.0, 230.0):
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 6.0)
        ]), 2)[0]
        # LR6_LP = Butt3_LP * Butt3_LP = (Butt2_LP * Butt1_LP)^2 -> m2[0] = -6 * h0_ref * b0_2^2 * b0_1^2
        b0_2 = butt_lp_exact(fc, 3)[0][0]
        b0_1_meas = math.sqrt(abs(m2[0]) / (6.0 * h0_ref * b0_2 * b0_2))

        # Test candidate float32 formulas for (a1, b0_lp)!
        w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(48000.0))
        sn = libm.sinf(ctypes.c_float(w0))
        cs = libm.cosf(ctypes.c_float(w0))
        # Candidate A: a1 = (sn - 1) / cs (Wait: check sign! For w0->0, (0-1)/1 = -1 -> YES! a1 = (sn-1)/cs!)
        a1_A = f32(f32(sn - 1.0) / cs)
        b0_A = f32(f32(1.0 + a1_A) * 0.5)
        # Candidate B: k = tanf(pi*fc/sr), a1 = (k-1)/(k+1), b0 = (1+a1)*0.5
        kf = libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(fc) / f32(48000.0))))
        a1_B = f32(f32(kf - 1.0) / f32(kf + 1.0))
        b0_B = f32(f32(1.0 + a1_B) * 0.5)
        # Candidate C: k = tan(pi*fc/sr) f64 -> a1 = f32((k-1)/(k+1)), b0 = f32((1+a1)*0.5)
        kd = math.tan(math.pi * fc / 48000.0)
        a1_C = f32((kd - 1.0) / (kd + 1.0))
        b0_C = f32(f32(1.0 + a1_C) * 0.5)
        # Candidate D: k = tanf(w0 * 0.5f), a1 = (k-1)/(k+1), b0 = (1+a1)*0.5
        kf2 = libm.tanf(ctypes.c_float(f32(w0 * 0.5)))
        a1_D = f32(f32(kf2 - 1.0) / f32(kf2 + 1.0))
        b0_D = f32(f32(1.0 + a1_D) * 0.5)
        # Candidate E: a1 = (1 - sn) / cs? No, negative: - (1-sn)/cs = (sn-1)/cs. What about (cs - 1 + ...)?
        # Candidate F: a1 = (sn - 1)/cs in double -> f32
        w0d = 2.0 * math.pi * fc / 48000.0
        a1_F = f32((math.sin(w0d) - 1.0) / math.cos(w0d))
        b0_F = f32(f32(1.0 + a1_F) * 0.5)
        # Candidate G: a1 = -cos(w0) / (1 + sin(w0))  [exact identity to (sin-1)/cos!]
        a1_G = f32(-cs / f32(1.0 + sn))
        b0_G = f32(f32(1.0 + a1_G) * 0.5)

        def ulp_diff(x, y):
            ix = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
            iy = struct.unpack("<i", struct.pack("<f", f32(y)))[0]
            return ix - iy

        print(f"  fc={fc:6.2f}: meas_b0={b0_1_meas:.9f} ({f32hex(b0_1_meas)}) | ulp: A={ulp_diff(b0_A, b0_1_meas):+4d} B={ulp_diff(b0_B, b0_1_meas):+4d} C={ulp_diff(b0_C, b0_1_meas):+4d} D={ulp_diff(b0_D, b0_1_meas):+4d} G={ulp_diff(b0_G, b0_1_meas):+4d}")
        if abs(fc - 119.6532) < 1e-2:
            print(f"    fc=119.65 a1 hex (exact AP1 is 0xbf7c057f): A={f32hex(a1_A)} B={f32hex(a1_B)} C={f32hex(a1_C)} D={f32hex(a1_D)} G={f32hex(a1_G)}")

    # =========================================================================
    # PART 2: Check WHY h_AI[0] = 2.0610585e-5 (0x37ace4e5) vs scipy 2.0610564e-5 (0x37ace4d9)!
    # =========================================================================
    print("\n=== PART 2: Check classic Elliptic design variants for h_AI[0] = 0x37ace4e5 ===")
    # Check (a) unwarped vs warped, (b) float32 prototype / bilinear, (c) Rp=1.0dB, Rs=100dB with 10^(Rs/20) vs sqrt(10^(Rs/10)-1),
    # (d) Parks & Burrus / Orfanidis / Antoniou exact 1-term/2-term q approximation, (e) ripple definition (1.0 dB vs 0.9999),
    # (f) MATLAB/Octave `ellip` at 44100/48000 or fs=8000*6!
    for name, rp, rs, wn in [
        ("exact (1, 100, 1/12)", 1.0, 100.0, 1.0 / 12.0),
        ("Rp=1, Rs=99.999987",   1.0, 99.999987, 1.0 / 12.0),
        ("Rp=1, Rs=100 (10^5)",  1.0, 20.0 * math.log10(math.sqrt(1e10 + 1.0)), 1.0 / 12.0),
        ("ellip Rp=1, Rs=99.9999", 1.0, 99.9999, 1.0 / 12.0),
    ]:
        _, _, kg = ellip(7, rp, rs, wn, output="zpk")
        print(f"  {name:26s}: k_g = {kg:.10e} ({f32hex(kg)})")

    # Test Antoniou/Parks-Burrus textbook Elliptic design with 1-term q0 vs 2-term q = q0 + 2*q0^5!
    # In textbook elliptic design:
    #   ep = sqrt(10^(Rp/10) - 1), es = sqrt(10^(Rs/10) - 1)
    #   k1 = ep / es -> k1' = sqrt(1 - k1^2)
    #   q0 = 0.5 * (1 - sqrt(k1')) / (1 + sqrt(k1'))   [Wait: for k1 tiny, k1' ~ 1, q0 ~ k1^2 / 16!]
    #   Actually textbook goes from fp, fs_stop -> k = fp/fs_stop -> q -> k1!
    #   WAIT A SECOND!! STOP EVERYTHING!!
    #   WHAT IF APPLE SPECIFIED `(fp, f_stop)` INSTEAD OF `(Rp, Rs)` — i.e., `ellip(7, Rp=1.0, Rs=100.0, fp=2000)` vs
    #   `(N=7, Rp=1.0, fp=2000, f_stop = 4000 Hz)`?!
    #   CHECK WHAT `Rs` YOU GET FOR `N=7, Rp=1.0 dB, fp=2000 Hz, f_stop = 4000 Hz`!!
    from scipy.special import ellipk
    wp = math.tan(math.pi * 2000.0 / 48000.0)
    ws = math.tan(math.pi * 4000.0 / 48000.0)
    k_fpfs = wp / ws
    m_fpfs = k_fpfs * k_fpfs
    K_m = ellipk(m_fpfs); Kp_m = ellipk(1.0 - m_fpfs)
    # Solve K(m1)/K'(m1) = K(m)/(N * K'(m)) for m1 = k1^2:
    tgt = K_m / (7.0 * Kp_m)
    lo, hi = 1e-30, 0.5
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if ellipk(mid) / ellipk(1.0 - mid) < tgt: lo = mid
        else: hi = mid
    k1_fpfs = math.sqrt(0.5 * (lo + hi))
    ep = math.sqrt(10.0 ** (1.0 / 10.0) - 1.0)
    es_fpfs = ep / k1_fpfs
    rs_fpfs = 10.0 * math.log10(1.0 + es_fpfs * es_fpfs)
    print(f"\n  Check N=7, Rp=1.0, fp=2000, f_stop=4000 Hz: implied Rs = {rs_fpfs:.6f} dB!")

    # Check if H_AI is a DIFFERENT sample-rate / frequency ratio, OR check H_AI when we run universal_host at DIFFERENT fs?
    # Wait: check ALL 3 stopband frequencies of scipy ellip(7, 1, 100, 1/12)!
    z, p, kg = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="zpk")
    print("  scipy ellip(7, 1, 100, 1/12) notch freqs (Hz):", sorted([abs(math.atan2(v.imag, v.real)) * 48000 / (2*math.pi) for v in z if v.imag > 1e-6]))

    # Check float32 rounding of `k_g` when computed from `a1, a2, b1` of `ellip(7, 1, 100, 1/12)`!
    # WAIT: What if Apple used **DIRECT FORM** / **hardcoded float32 constants** from a filter tool (e.g. 6-7 significant digits)?
    # Check what happens if each of the 11 numbers of `scipy` is rounded to 6, 7, 8 decimal digits!
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    for nd in (5, 6, 7, 8):
        # Round unity-DC SOS to nd significant digits
        prod = 1.0
        for i, r in enumerate(sos_sc):
            sc = (1.0 + r[4] + r[5]) / (r[0] + r[1] + r[2])
            b0_r = float(f"{r[0]*sc:.{nd}g}")
            prod *= b0_r
        print(f"  unity-DC b0 rounded to {nd} sig figs: prod = {prod:.10e} ({f32hex(prod)})")


if __name__ == "__main__":
    main()
