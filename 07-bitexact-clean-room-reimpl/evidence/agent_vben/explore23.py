import array
import ctypes
import math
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


def butt_bg(fc, order, hp, sr=48000.0):
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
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

    href_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512), 2)[0]
    hp4 = butt_bg(fc, 4, True)
    alo3 = ap_biquad(butt_bg(fc, 3, True))
    ahi3 = ap_biquad(butt_bg(fhi, 3, True))

    print("=== 1. Test ALL block orderings on STOCK Pure Side ===")
    for name, seq in [
        ("hp4, hp4, alo3, ahi3", hp4 + hp4 + alo3 + ahi3),
        ("hp4, hp4, ahi3, alo3", hp4 + hp4 + ahi3 + alo3),
        ("alo3, ahi3, hp4, hp4", alo3 + ahi3 + hp4 + hp4),
        ("ahi3, alo3, hp4, hp4", ahi3 + alo3 + hp4 + hp4),
        ("hp4, alo3, hp4, ahi3", hp4 + alo3 + hp4 + ahi3),
        ("hp4, hp4, alo2, ahi2, alo1, ahi1", hp4 + hp4 + [alo3[0], ahi3[0], alo3[1], ahi3[1]]),
        ("hp4, hp4, ahi2, alo2, ahi1, alo1", hp4 + hp4 + [ahi3[0], alo3[0], ahi3[1], alo3[1]]),
    ]:
        oL, _ = run_biquadm(seq, iL, iR, 512)
        c = oracle.compare_f32(href_st, oL)
        print(f"  {name:36s}: exact={c['exact']} diffs={c['diffs']:3d} max_ulp={c['max_ulp']:6d} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    print("\n=== 2. Isolate EACH sub-filter at fc=119.65323638916016, fhi=374.98126220703125 ===")
    # 2a: p3=4, p5=4, p6=4 at fc=fhi=119.653236...
    h_44 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fc), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    hp2_fc = butt_bg(fc, 2, True)
    ap2_fc = ap_biquad(hp2_fc)
    oL, _ = run_biquadm(hp2_fc * 2 + ap2_fc * 2, iL, iR, 512)
    print("  p3=4,p5=4,p6=4 (fc=119.65) raw:", oracle.fmt_cmp("", oracle.compare_f32(h_44, oL)))
    # Find exact db0 for hp2_fc
    (b0_0, _, _), (_, a1_0, a2_0) = hp2_fc[0]
    for db0 in range(-3, 4):
        b0 = f32_add_ulp(b0_0, db0)
        hp = ((b0, -2.0 * b0, b0), (1.0, a1_0, a2_0))
        ap = ((a2_0, a1_0, 1.0), (1.0, a1_0, a2_0))
        oL, _ = run_biquadm([hp, hp, ap, ap], iL, iR, 512)
        if oL.tobytes() == h_44.tobytes():
            print(f"    -> EXACT 0-ULP at db0={db0:+d} (a1, a2 exact!)")
            hp2_exact = hp
            ap2_exact = ap

    # 2b: p3=8, p5=4, p6=4 at fc=fhi=119.653236...
    h_844 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 8.0),
        ("VirtBass", 4, fc), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    oL, _ = run_biquadm(hp4 + hp4 + [ap2_exact, ap2_exact], iL, iR, 512)
    print("  p3=8,p5=4,p6=4 (fc=119.65) raw:", oracle.fmt_cmp("", oracle.compare_f32(h_844, oL)))
    # Search ±2 ULP on b0, a1, a2 of hp4[0], hp4[1]
    (b0_0, _, _), (_, a1_0, a2_0) = hp4[0]
    (b0_1, _, _), (_, a1_1, a2_1) = hp4[1]
    hit8 = None
    for db0 in range(-2, 3):
        for db1 in range(-2, 3):
            for da2_0 in range(-1, 2):
                for da2_1 in range(-1, 2):
                    s0 = ((f32_add_ulp(b0_0, db0), -2.0 * f32_add_ulp(b0_0, db0), f32_add_ulp(b0_0, db0)), (1.0, a1_0, f32_add_ulp(a2_0, da2_0)))
                    s1 = ((f32_add_ulp(b0_1, db1), -2.0 * f32_add_ulp(b0_1, db1), f32_add_ulp(b0_1, db1)), (1.0, a1_1, f32_add_ulp(a2_1, da2_1)))
                    oL, _ = run_biquadm([s0, s1, s0, s1, ap2_exact, ap2_exact], iL, iR, 512)
                    if oL.tobytes() == h_844.tobytes():
                        hit8 = (db0, db1, da2_0, da2_1, s0, s1)
                        print(f"    -> p3=8 EXACT 0-ULP at db0=({db0:+d},{db1:+d}), da2=({da2_0:+d},{da2_1:+d})!")
                        break
                if hit8: break
            if hit8: break
        if hit8: break

    # 2c: p3=4, p5=6, p6=4 at fc=119.65, fhi=119.65 (check alo3!)
    h_464 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fc), ("VirtBass", 5, 6.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    oL, _ = run_biquadm([hp2_exact, hp2_exact, ap2_exact] + alo3, iL, iR, 512)
    print("  p3=4,p5=6,p6=4 (alo3 @ 119.65):", oracle.fmt_cmp("", oracle.compare_f32(h_464, oL)))

    # 2d: p3=4, p5=6, p6=4 at fc=119.65, fhi=374.98 (check ahi3!)
    h_464h = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fhi), ("VirtBass", 5, 6.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    oL, _ = run_biquadm([hp2_exact, hp2_exact, ap2_exact] + ahi3, iL, iR, 512)
    print("  p3=4,p5=6,p6=4 (ahi3 @ 374.98):", oracle.fmt_cmp("", oracle.compare_f32(h_464h, oL)))

    # 2e: Now combine hit8 + alo3 + ahi3 on STOCK!
    if hit8:
        _, _, _, _, s0, s1 = hit8
        for name, seq in [
            ("s0,s1,s0,s1, alo3, ahi3", [s0, s1, s0, s1] + alo3 + ahi3),
            ("s0,s1,s0,s1, ahi3, alo3", [s0, s1, s0, s1] + ahi3 + alo3),
        ]:
            oL, _ = run_biquadm(seq, iL, iR, 512)
            print(f"  STOCK with exact hp4 ({name}):", oracle.fmt_cmp("", oracle.compare_f32(href_st, oL)))


if __name__ == "__main__":
    main()
