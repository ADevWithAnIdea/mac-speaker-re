import array
import cmath
import ctypes
import math
import struct
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip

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
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(x, y):
    ix = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
    iy = struct.unpack("<i", struct.pack("<f", f32(y)))[0]
    return ix - iy


def main():
    # =========================================================================
    # 1. Check exact 1st-order `a1` formula that hits 0xbf7c057f at fc=119.653236!
    # =========================================================================
    print("=== 1. Test 1st-order a1 formulas across 5 freqs (and fc=119.6532 exact 0xbf7c057f) ===")
    im = array.array("f", [0.0] * 128); im[0] = 1.0; im[1] = 1.0
    h0_ref = struct.unpack("<f", struct.pack("<I", 0x37ACE4E5))[0]
    for fc in (60.0, 100.0, 119.65323638916016, 150.0, 230.0):
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 6.0)
        ]), 2)[0]
        b0_2 = butt_lp_exact(fc, 3)[0][0]
        b0_1_meas = math.sqrt(abs(m2[0]) / (6.0 * h0_ref * b0_2 * b0_2))
        a1_meas_est = f32(2.0 * b0_1_meas - 1.0)

        w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(48000.0))
        sn = libm.sinf(ctypes.c_float(w0))
        cs = libm.cosf(ctypes.c_float(w0))
        # Test:
        #   F1: gamma = 1 / tanf(pi*fc/sr); a1 = (1 - gamma) / (1 + gamma)
        tf = libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(fc) / f32(48000.0))))
        gam1 = f32(1.0 / tf)
        a1_F1 = f32(f32(1.0 - gam1) / f32(1.0 + gam1))
        #   F2: alpha = sinf(w0) / (1 + cosf(w0)) -> (alpha - 1) / (alpha + 1)
        al2 = f32(sn / f32(1.0 + cs))
        a1_F2 = f32(f32(al2 - 1.0) / f32(al2 + 1.0))
        #   F3: same as 2nd-order with d = 2.0f! WAIT A SECOND!!
        #       Check 2nd-order formula with order=1, j=0: d = 2*sin(pi/2) = 2.0f, alpha = sn,
        #       a2 = (1 - sn) / (1 + sn) -> sqrt? No: what is (1 - sn) / cs? Wait: -cs / (1 + sn) = (sn - 1) / cs!
        #       Wait: what is (1.0f - tanf(w0/2)) / (1.0f + tanf(w0/2)) negated?
        a1_F3 = f32(-f32(1.0 - tf) / f32(1.0 + tf))
        #   F4: double w0 = 2*pi*fc/sr, tan(w0/2) in f32 via tanf(f32(w0/2)) with -(1-t)/(1+t)
        tf2 = libm.tanf(ctypes.c_float(f32(0.5 * w0)))
        a1_F4 = f32(-f32(1.0 - tf2) / f32(1.0 + tf2))
        #   F5: exp(-w0)? No, check!
        #   F6: double k = tan(pi * float(fc) / 48000.0), a1 = f32((k-1)/(k+1))
        kd = math.tan(math.pi * f32(fc) / 48000.0)
        a1_F6 = f32((kd - 1.0) / (kd + 1.0))
        #   F7: k = (1 - cosf(w0)) / sinf(w0)
        k7 = f32(f32(1.0 - cs) / sn)
        a1_F7 = f32(f32(k7 - 1.0) / f32(k7 + 1.0))
        #   F8: AudioDSP standard 1-pole bilinear: C = 1/tan(pi*fc/sr) in double -> (1-C)/(1+C)
        Cd = 1.0 / math.tan(math.pi * f32(fc) / 48000.0)
        a1_F8 = f32((1.0 - Cd) / (1.0 + Cd))
        #   F9: C = cosf(w0/2)/sinf(w0/2) -> (1-C)/(1+C)
        h_w0 = f32(f32(math.pi) * f32(fc) / f32(48000.0))
        C9 = f32(libm.cosf(ctypes.c_float(h_w0)) / libm.sinf(ctypes.c_float(h_w0)))
        a1_F9 = f32(f32(1.0 - C9) / f32(1.0 + C9))

        b0s = [f32(f32(1.0 + a) * 0.5) for a in (a1_F1, a1_F2, a1_F3, a1_F4, a1_F6, a1_F7, a1_F8, a1_F9)]
        diffs = [ulp_diff(b, b0_1_meas) for b in b0s]
        print(f"  fc={fc:6.2f}: meas={f32hex(b0_1_meas)} | F1..F9 b0 ulp: " + " ".join(f"{d:+4d}" for d in diffs))
        if abs(fc - 119.6532) < 1e-2:
            print("    fc=119.65 a1 hex (target 0xbf7c057f):", [f32hex(a) for a in (a1_F1, a1_F2, a1_F3, a1_F4, a1_F6, a1_F7, a1_F8, a1_F9)])

    # =========================================================================
    # 2. Check Monitor=2 on clean impulse (p3=4, fc=230, bs=1) when ONLY g_tot is nudged to 0x37ace4e5!
    # =========================================================================
    print("\n=== 2. Check clean impulse (p3=4, fc=230, bs=1) with g_tot = 0x37ace4e5 + coordinate ULP polish ===")
    N = 1024
    im_c = array.array("f", [0.0] * (N * 2)); im_c[0] = 1.0; im_c[1] = 1.0
    xm_c = array.array("f", [1.0] + [0.0] * (N - 1))
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_512 = oracle.deinterleave(oracle.run_box("VirtBass", im_c, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm_c, 1)
    yl5 = run_t3(lib_bq, lp4, xm_c, 512)
    up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    # Build (3, 1, 2, 0) with g_tot = 0x37ace4e5 vs 0x37ace4d9
    for g_label, g_val in [("scipy 0x37ace4d9", float(sos_sc[0, 0])), ("meas  0x37ace4e5", h0_ref)]:
        secs = [
            (1.0, f32(sos_sc[3, 1]), 1.0, f32(sos_sc[3, 4]), f32(sos_sc[3, 5])),
            (1.0, f32(sos_sc[1, 1]), 1.0, f32(sos_sc[1, 4]), f32(sos_sc[1, 5])),
            (1.0, f32(sos_sc[2, 1]), 1.0, f32(sos_sc[2, 4]), f32(sos_sc[2, 5])),
            (f32(g_val), f32(g_val), 0.0, f32(sos_sc[0, 4]), 0.0),
        ]
        c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, secs, up1, 1))
        c5 = oracle.compare_f32(m2_512, run_t3(lib_bq, secs, up5, 512))
        print(f"  {g_label}: bs=1 SNR={c1['snr_db']:.2f}dB (ulp={c1['max_ulp']}) | bs=512 SNR={c5['snr_db']:.2f}dB (ulp={c5['max_ulp']})")

    # =========================================================================
    # 3. WAIT A SECOND! Check m2_1[0..20] - pred[0..20]!! Look at the EXACT first samples!!
    # =========================================================================
    secs_m = [
        (1.0, f32(sos_sc[3, 1]), 1.0, f32(sos_sc[3, 4]), f32(sos_sc[3, 5])),
        (1.0, f32(sos_sc[1, 1]), 1.0, f32(sos_sc[1, 4]), f32(sos_sc[1, 5])),
        (1.0, f32(sos_sc[2, 1]), 1.0, f32(sos_sc[2, 4]), f32(sos_sc[2, 5])),
        (f32(h0_ref), f32(h0_ref), 0.0, f32(sos_sc[0, 4]), 0.0),
    ]
    p1 = run_t3(lib_bq, secs_m, up1, 1)
    print("\n=== 3. First 18 samples of m2_1 vs pred (g=0x37ace4e5) ===")
    for n in range(18):
        ud = ulp_diff(p1[n], m2_1[n])
        print(f"  n={n:2d}: oracle={m2_1[n]:+.8e} ({f32hex(m2_1[n])})  pred={p1[n]:+.8e} ({f32hex(p1[n])})  ulp={ud:+5d}")


if __name__ == "__main__":
    main()
