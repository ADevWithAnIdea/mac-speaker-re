import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp


def f32_hex(x):
    return hex(struct.unpack("I", struct.pack("f", x))[0])


def run_vdsp_biquad_f64(coeffs_list, x_arr, bs):
    M = len(coeffs_list)
    c_flat = (ctypes.c_double * (5 * M))()
    for i, (b0, b1, b2, a1, a2) in enumerate(coeffs_list):
        c_flat[5 * i + 0] = b0
        c_flat[5 * i + 1] = b1
        c_flat[5 * i + 2] = b2
        c_flat[5 * i + 3] = a1
        c_flat[5 * i + 4] = a2
    delay = (ctypes.c_double * (2 * M + 2))()
    N = len(x_arr)
    out = array.array("f", [0.0]) * N
    for pos in range(0, N, bs):
        n = min(bs, N - pos)
        xin = array.array("f", x_arr[pos:pos + n])
        yout = array.array("f", [0.0]) * n
        mp.prim.mac_biquad_vdsp_f64(c_flat, M, delay, mp.as_f32_ptr(xin), mp.as_f32_ptr(yout), n)
        out[pos:pos + n] = yout
    return out


def butterworth_sos(fc, order, highpass, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    sos = []
    n = order
    if n % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b = (norm, -norm, 0.0) if highpass else (k * norm, k * norm, 0.0)
        a = (1.0, (k - 1.0) * norm, 0.0)
        sos.append((b, a))
    for j in range(n // 2):
        alpha_p = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * n))
        k2 = k * k
        norm = 1.0 / (1.0 + alpha_p * k + k2)
        b = (norm, -2.0 * norm, norm) if highpass else (k2 * norm, 2.0 * k2 * norm, k2 * norm)
        a = (1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - alpha_p * k + k2) * norm)
        sos.append((b, a))
    return sos


def allpass_from_sos_biquad_bug(sos):
    """Exact 2nd-order allpass formula b=[a2, a1, 1], a=[1, a1, a2], even when a2=0!"""
    ap = []
    for (b, a) in sos:
        ap.append(((a[2], a[1], 1.0), (1.0, a[1], a[2])))
    return ap


def run_cascade_df1_f32(coeffs_list, x_arr):
    # Direct Form I in f32
    y = array.array("f", x_arr)
    for b0, b1, b2, a1, a2 in coeffs_list:
        out = array.array("f", [0.0]) * len(y)
        delay = (ctypes.c_float * 4)()
        mp.prim.mac_biquad_df1_f32(b0, b1, b2, a1, a2, delay, mp.as_f32_ptr(y), mp.as_f32_ptr(out), len(y))
        y = out
    return y


def run_cascade_tdf2_f32(coeffs_list, x_arr):
    y = array.array("f", x_arr)
    for b0, b1, b2, a1, a2 in coeffs_list:
        out = array.array("f", [0.0]) * len(y)
        z1 = ctypes.c_float(0.0)
        z2 = ctypes.c_float(0.0)
        mp.prim.mac_biquad_tdf2_f32(b0, b1, b2, a1, a2, ctypes.byref(z1), ctypes.byref(z2), mp.as_f32_ptr(y), mp.as_f32_ptr(out), len(y))
        y = out
    return y


def run_cascade_tdf2_f64(coeffs_list, x_arr):
    y = array.array("f", x_arr)
    for b0, b1, b2, a1, a2 in coeffs_list:
        out = array.array("f", [0.0]) * len(y)
        z1 = ctypes.c_double(0.0)
        z2 = ctypes.c_double(0.0)
        mp.prim.mac_biquad_tdf2_f64(b0, b1, b2, a1, a2, ctypes.byref(z1), ctypes.byref(z2), mp.as_f32_ptr(y), mp.as_f32_ptr(out), len(y))
        y = out
    return y


def main():
    N = 1024
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0
    x_imp = array.array("f", [1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    f_hi = float(params[4]["val"])

    hp4 = butterworth_sos(fc, 2, True) * 2
    alo1 = allpass_from_sos_biquad_bug(butterworth_sos(fc, 1, True))
    ahi1 = allpass_from_sos_biquad_bug(butterworth_sos(f_hi, 1, True))
    c_simp = [(b[0], b[1], b[2], a[1], a[2]) for b, a in (hp4 + alo1 + ahi1)]

    print("=== 1. vDSP_biquadD (f64) block-size behavior ===")
    v512 = run_vdsp_biquad_f64(c_simp, x_imp, 512)
    for bs in (1, 2, 3, 4, 8):
        vb = run_vdsp_biquad_f64(c_simp, x_imp, bs)
        c = oracle.compare_f32(v512, vb)
        print(f"  vDSP_biquadD bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} first={c['first_diff']}")

    print("\n=== 2. Compare simplest (p3=4, p5=2, p6=2) against f64/f32 biquads ===")
    h_simp512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0)
    ]), 2)[0]
    h_simp1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0)
    ]), 2)[0]
    print("  oracle simp bs=1 vs bs=512:", oracle.fmt_cmp("", oracle.compare_f32(h_simp512, h_simp1)))

    for name, y in [
        ("vDSP_biquadD (bs=512)", run_vdsp_biquad_f64(c_simp, x_imp, 512)),
        ("vDSP_biquadD (bs=1)",   run_vdsp_biquad_f64(c_simp, x_imp, 1)),
        ("TDF2 f64 (f32 inter)",  run_cascade_tdf2_f64(c_simp, x_imp)),
        ("TDF2 f32",              run_cascade_tdf2_f32(c_simp, x_imp)),
        ("DF1 f32",               run_cascade_df1_f32(c_simp, x_imp)),
    ]:
        c512 = oracle.compare_f32(h_simp512, y)
        c1 = oracle.compare_f32(h_simp1, y)
        print(f"  {name:24s} vs bs=512: max_abs={c512['max_abs']:.3e} SNR={c512['snr_db']:.2f}dB | vs bs=1: max_abs={c1['max_abs']:.3e} SNR={c1['snr_db']:.2f}dB")

    print("\n=== 3. Check stock (p3=6.88, p5=5.07, p6=5.07) vs vDSP_biquadD & TDF2 f64 ===")
    h_st512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    h_st1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1), 2)[0]
    hp8 = butterworth_sos(fc, 4, True) * 2
    alo3 = allpass_from_sos_biquad_bug(butterworth_sos(fc, 3, True))
    ahi3 = allpass_from_sos_biquad_bug(butterworth_sos(f_hi, 3, True))
    c_stock = [(b[0], b[1], b[2], a[1], a[2]) for b, a in (hp8 + alo3 + ahi3)]

    for name, y in [
        ("vDSP_biquadD (bs=512)", run_vdsp_biquad_f64(c_stock, x_imp, 512)),
        ("vDSP_biquadD (bs=1)",   run_vdsp_biquad_f64(c_stock, x_imp, 1)),
        ("TDF2 f64",              run_cascade_tdf2_f64(c_stock, x_imp)),
    ]:
        c512 = oracle.compare_f32(h_st512, y)
        c1 = oracle.compare_f32(h_st1, y)
        print(f"  {name:24s} vs bs=512: max_abs={c512['max_abs']:.3e} SNR={c512['snr_db']:.2f}dB | vs bs=1: max_abs={c1['max_abs']:.3e} SNR={c1['snr_db']:.2f}dB")

    # 4. WAIT: Why was bs=1 different from bs=2..512 on oracle simp? Let's check for p5=4, p6=4 too!
    print("\n=== 4. Check oracle bs=1 vs bs=2..512 for p3=4, p5=4, p6=4 (zero latency!) ===")
    h_44_512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
    ]), 2)[0]
    for bs in (1, 2, 3, 4, 8):
        hb = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=bs, overrides=[
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]
        c = oracle.compare_f32(h_44_512, hb)
        print(f"  p3=4,p5=4,p6=4 bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} first={c['first_diff']}")

    # 5. Check Pure Side on real noise signal for bs=1,2,3,4,5,6,7,8,16,512!
    print("\n=== 5. Check Pure Side on random noise for bs=1..16 vs 512 ===")
    import random
    rng = random.Random(42)
    noise_side = array.array("f", [0.0] * (512 * 2))
    for i in range(512):
        v = rng.uniform(-0.5, 0.5)
        noise_side[2 * i] = v
        noise_side[2 * i + 1] = -v
    n512 = oracle.run_box("VirtBass", noise_side, block_size=512)
    for bs in (1, 2, 3, 4, 5, 6, 7, 8, 16):
        nb = oracle.run_box("VirtBass", noise_side, block_size=bs)
        c = oracle.compare_f32(n512, nb)
        print(f"  noise_side bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
