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


def run_vdsp_biquad_f32(coeffs_list, x_arr, bs):
    # coeffs_list: list of (b0, b1, b2, a1, a2) as float64
    M = len(coeffs_list)
    c_flat = (ctypes.c_double * (5 * M))()
    for i, (b0, b1, b2, a1, a2) in enumerate(coeffs_list):
        c_flat[5 * i + 0] = b0
        c_flat[5 * i + 1] = b1
        c_flat[5 * i + 2] = b2
        c_flat[5 * i + 3] = a1
        c_flat[5 * i + 4] = a2
    delay = (ctypes.c_float * (2 * M + 2))()
    N = len(x_arr)
    out = array.array("f", [0.0]) * N
    for pos in range(0, N, bs):
        n = min(bs, N - pos)
        xin = array.array("f", x_arr[pos:pos + n])
        yout = array.array("f", [0.0]) * n
        mp.prim.mac_biquad_vdsp_f32(c_flat, M, delay, mp.as_f32_ptr(xin), mp.as_f32_ptr(yout), n)
        out[pos:pos + n] = yout
    return out


def butterworth_sos(fc, order, highpass, sr=48000.0, unwarped=False, use_f32_math=False):
    if use_f32_math:
        if unwarped:
            k = mp.f32(mp.f32(math.pi * fc) / mp.f32(sr))
        else:
            k = mp.libm.tanf(mp.f32(math.pi * fc / sr))
    else:
        k = (math.pi * fc / sr) if unwarped else math.tan(math.pi * fc / sr)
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


def allpass_from_sos(sos):
    ap = []
    for (b, a) in sos:
        if abs(a[2]) < 1e-12:
            ap.append(((a[1], 1.0, 0.0), (1.0, a[1], 0.0)))
        else:
            ap.append(((a[2], a[1], 1.0), (1.0, a[1], a[2])))
    return ap


def main():
    N = 1024
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0

    # 1. Check p5=4, p6=4 (no odd-order AP!)
    print("=== 1. Check delay for (p5, p6) in {(2,2), (2,4), (4,2), (4,4), (6,6)} ===")
    for p5, p6 in [(2, 2), (2, 4), (4, 2), (4, 4), (6, 6)]:
        h = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
            ("VirtBass", 3, 4.0), ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6))
        ]), 2)[0]
        print(f"  p5={p5}, p6={p6}: h[0..5] = {[round(x, 7) for x in h[:6]]}")

    # 2. Test vDSP_biquad block-size behavior on a simple cascade!
    print("\n=== 2. Check vDSP_biquad block-size behavior (bs=1,2,3,4,8,512) ===")
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    f_hi = float(params[4]["val"])

    hp4 = butterworth_sos(fc, 2, True) * 2
    ap1_lo = allpass_from_sos(butterworth_sos(fc, 1, True))
    ap1_hi = allpass_from_sos(butterworth_sos(f_hi, 1, True))
    sos_simp = hp4 + ap1_lo + ap1_hi
    c_simp = [(b[0], b[1], b[2], a[1], a[2]) for b, a in sos_simp]
    x_imp = array.array("f", [1.0] + [0.0] * (N - 1))

    v512 = run_vdsp_biquad_f32(c_simp, x_imp, 512)
    for bs in (1, 2, 3, 4, 8):
        vb = run_vdsp_biquad_f32(c_simp, x_imp, bs)
        c = oracle.compare_f32(v512, vb)
        print(f"  vDSP_biquad bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} first={c['first_diff']}")

    # 3. Compare vDSP_biquad vs oracle on simplest case (p3=4, p5=2, p6=2) AND stock (p3=6.88, p5=5.07, p6=5.07)!
    print("\n=== 3. Compare vDSP_biquad (warped vs unwarped, f64 vs f32 coeffs) vs oracle ===")
    h_simp = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0)
    ]), 2)[0]
    h_simp_bs1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0)
    ]), 2)[0]
    h_stock = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    h_stock_bs1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1), 2)[0]

    for unwarped in (False, True):
        for use_f32_math in (False, True):
            for quant_c in (False, True):
                hp = butterworth_sos(fc, 2, True, unwarped=unwarped, use_f32_math=use_f32_math) * 2
                alo = allpass_from_sos(butterworth_sos(fc, 1, True, unwarped=unwarped, use_f32_math=use_f32_math))
                ahi = allpass_from_sos(butterworth_sos(f_hi, 1, True, unwarped=unwarped, use_f32_math=use_f32_math))
                sos = hp + alo + ahi
                c_list = [(b[0], b[1], b[2], a[1], a[2]) for b, a in sos]
                if quant_c:
                    c_list = [tuple(mp.f32(v) for v in c) for c in c_list]
                y = run_vdsp_biquad_f32(c_list, x_imp, 512)
                pred = array.array("f", [0.0, 0.0] + list(y[:-2]))
                cmp = oracle.compare_f32(h_simp, pred)
                print(f"  simp unw={str(unwarped):5s} f32m={str(use_f32_math):5s} qc={str(quant_c):5s}: max_abs={cmp['max_abs']:.3e} max_ulp={cmp['max_ulp']} SNR={cmp['snr_db']:.2f}dB first={cmp['first_diff']}")

    # Also test stock!
    print("\n=== 4. Stock Pure Side vs vDSP_biquad (bs=512 and bs=1) ===")
    for unwarped in (False, True):
        for quant_c in (False, True):
            hp = butterworth_sos(fc, 4, True, unwarped=unwarped) * 2
            alo = allpass_from_sos(butterworth_sos(fc, 3, True, unwarped=unwarped))
            ahi = allpass_from_sos(butterworth_sos(f_hi, 3, True, unwarped=unwarped))
            sos = hp + alo + ahi
            c_list = [(b[0], b[1], b[2], a[1], a[2]) for b, a in sos]
            if quant_c:
                c_list = [tuple(mp.f32(v) for v in c) for c in c_list]
            for bs, href in [(512, h_stock), (1, h_stock_bs1)]:
                y = run_vdsp_biquad_f32(c_list, x_imp, bs)
                pred = array.array("f", [0.0, 0.0] + list(y[:-2]))
                cmp = oracle.compare_f32(href, pred)
                print(f"  stock bs={bs:3d} unw={str(unwarped):5s} qc={str(quant_c):5s}: max_abs={cmp['max_abs']:.3e} max_ulp={cmp['max_ulp']} SNR={cmp['snr_db']:.2f}dB first={cmp['first_diff']}")


if __name__ == "__main__":
    main()
