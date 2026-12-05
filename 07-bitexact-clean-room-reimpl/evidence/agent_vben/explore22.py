import array
import ctypes
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
lib = ctypes.CDLL(str(SCRATCH / "libvdsp_probe.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.test_biquadm_f32.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]
def f32_add_ulp(x, du): return struct.unpack("f", struct.pack("I", (u32(x) + du) & 0xFFFFFFFF))[0]


def run_biquadm(sos_list, inL, inR, bs=512):
    M = len(sos_list)
    N = len(inL)
    c_m = (ctypes.c_double * (M * 2 * 5))()
    for i, (b, a) in enumerate(sos_list):
        for ch in (0, 1):
            base = (i * 2 + ch) * 5
            c_m[base + 0] = b[0]
            c_m[base + 1] = b[1]
            c_m[base + 2] = b[2]
            c_m[base + 3] = a[1]
            c_m[base + 4] = a[2]
    oL = array.array("f", [0.0]) * N
    oR = array.array("f", [0.0]) * N
    lib.test_biquadm_f32(c_m, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(inR), mp.as_f32_ptr(oL), mp.as_f32_ptr(oR), N, bs)
    return oL, oR


def butt_bg_2nd_then_1st(fc, order, hp, sr=48000.0):
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
        # Butterworth pole angle theta = (2j+1)*pi/(2*order), d = 2*sin(theta)
        # Note: j=0 is smallest sin (highest Q), j=order//2-1 is largest sin (lowest Q)
        d = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))))
        alpha = f32(f32(sn * f32(0.5)) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        if hp:
            b0 = f32(f32(f32(1.0 - a1) + a2) * f32(0.25))
            sos.append(((b0, f32(-2.0 * b0), b0), (1.0, a1, a2)))
        else:
            b0 = f32(f32(f32(1.0 + a1) + a2) * f32(0.25))
            sos.append(((b0, f32(2.0 * b0), b0), (1.0, a1, a2)))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(1.0 / (1.0 + k)) if hp else f32(k / (1.0 + k))
        if hp:
            sos.append(((b0, -b0, 0.0), (1.0, a1, 0.0)))
        else:
            sos.append(((b0, b0, 0.0), (1.0, a1, 0.0)))
    return sos


def ap_biquad(sos):
    return [((a[2], a[1], 1.0), (1.0, a[1], a[2])) for b, a in sos]


def main():
    N = 128
    imp_s = array.array("f", [0.0] * (N * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    iL = array.array("f", [1.0] + [0.0] * (N - 1))
    iR = array.array("f", [-1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    print("=== 1. Check STOCK AID37 Pure Side: perturb ONLY hp4[0], hp4[1] (b0, a1, a2) ===")
    href_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512), 2)[0]
    hp4 = butt_bg_2nd_then_1st(fc, 4, True)
    alo3 = ap_biquad(butt_bg_2nd_then_1st(fc, 3, True))
    ahi3 = ap_biquad(butt_bg_2nd_then_1st(fhi, 3, True))

    # First check baseline with hp4 in BOTH orders [j0, j1] and [j1, j0]
    for name, h in [("[j0, j1]", hp4), ("[j1, j0]", list(reversed(hp4)))]:
        oL, _ = run_biquadm(h + h + alo3 + ahi3, iL, iR, 512)
        c = oracle.compare_f32(href_st, oL)
        print(f"  baseline {name}: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    # Search ±2 ULP on b0 of hp4[0] and hp4[1] ONLY (keeping a1, a2 fixed!)
    print("  Searching ±3 ULP on b0_0, b0_1 (a1, a2 fixed to beta/gamma)...")
    for name, h in [("[j0, j1]", hp4), ("[j1, j0]", list(reversed(hp4)))]:
        (b0_0, _, _), (_, a1_0, a2_0) = h[0]
        (b0_1, _, _), (_, a1_1, a2_1) = h[1]
        for d0 in range(-3, 4):
            for d1 in range(-3, 4):
                s0 = ((f32_add_ulp(b0_0, d0), -2.0 * f32_add_ulp(b0_0, d0), f32_add_ulp(b0_0, d0)), (1.0, a1_0, a2_0))
                s1 = ((f32_add_ulp(b0_1, d1), -2.0 * f32_add_ulp(b0_1, d1), f32_add_ulp(b0_1, d1)), (1.0, a1_1, a2_1))
                oL, _ = run_biquadm([s0, s1, s0, s1] + alo3 + ahi3, iL, iR, 512)
                c = oracle.compare_f32(href_st, oL)
                if c["diffs"] == 0 or c["max_abs"] < 5e-7:
                    print(f"    {name} db0=({d0:+d},{d1:+d}): exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    # Also check ±1 ULP on a1, a2 of hp4[0], hp4[1] if needed!
    # Wait: first check if `sin(theta)` in `d = 2*sin((2j+1)*pi/8)` was computed in f64 vs f32!
    print("\n=== 2. Check f64 vs f32 for d=2*sin((2j+1)*pi/8) in hp4 ===")
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(48000.0))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    for j in (0, 1):
        d_f32 = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(8))))
        d_f64 = f32(2.0 * math.sin((2 * j + 1) * math.pi / 8.0))
        a_f32 = f32(f32(sn * f32(0.5)) * d_f32)
        a_f64 = f32(f32(sn * f32(0.5)) * d_f64)
        a2_32 = f32(f32(1.0 - a_f32) / f32(1.0 + a_f32))
        a2_64 = f32(f32(1.0 - a_f64) / f32(1.0 + a_f64))
        a1_32 = f32(-cs * f32(1.0 + a2_32))
        a1_64 = f32(-cs * f32(1.0 + a2_64))
        print(f"  j={j}: a2 diff={u32(a2_32)-u32(a2_64):+d} a1 diff={u32(a1_32)-u32(a1_64):+d}")

    # Test with f64 d -> search db0
    print("\n=== 3. Check `p3=8` alone by setting p5=4, p6=4, fc=fhi=100 ===")
    href8 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, 100.0), ("VirtBass", 3, 8.0),
        ("VirtBass", 4, 100.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    a1_100 = struct.unpack("f", struct.pack("I", 0xbffda16a))[0]
    a2_100 = struct.unpack("f", struct.pack("I", 0x3f7b4df4))[0]
    ap100 = ((a2_100, a1_100, 1.0), (1.0, a1_100, a2_100))
    hp4_100 = butt_bg_2nd_then_1st(100.0, 4, True)
    for name, h in [("[j0, j1]", hp4_100), ("[j1, j0]", list(reversed(hp4_100)))]:
        oL, _ = run_biquadm(h + h + [ap100, ap100], iL, iR, 512)
        c = oracle.compare_f32(href8, oL)
        print(f"  p3=8 fc=100 {name}: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    # Search ±2 ULP on b0_0, b0_1, a1_0, a2_0, a1_1, a2_1 on p3=8 fc=100!
    (b0_0, _, _), (_, a1_0, a2_0) = hp4_100[0]
    (b0_1, _, _), (_, a1_1, a2_1) = hp4_100[1]
    for name, swap in [("[j0, j1]", False), ("[j1, j0]", True)]:
        for d0 in range(-3, 4):
            for d1 in range(-3, 4):
                s0 = ((f32_add_ulp(b0_0, d0), -2.0 * f32_add_ulp(b0_0, d0), f32_add_ulp(b0_0, d0)), (1.0, a1_0, a2_0))
                s1 = ((f32_add_ulp(b0_1, d1), -2.0 * f32_add_ulp(b0_1, d1), f32_add_ulp(b0_1, d1)), (1.0, a1_1, a2_1))
                seq = ([s1, s0, s1, s0] if swap else [s0, s1, s0, s1]) + [ap100, ap100]
                oL, _ = run_biquadm(seq, iL, iR, 512)
                c = oracle.compare_f32(href8, oL)
                if c["diffs"] == 0 or c["max_abs"] < 3e-7:
                    print(f"    p3=8 fc=100 {name} db0=({d0:+d},{d1:+d}): exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")


if __name__ == "__main__":
    main()
