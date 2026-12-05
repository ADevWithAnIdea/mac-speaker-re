import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def butterworth_sos(fc, order, highpass, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    sos = []
    n = order
    if n % 2 == 1:
        norm = 1.0 / (1.0 + k)
        if highpass:
            b = (norm, -norm, 0.0)
        else:
            b = (k * norm, k * norm, 0.0)
        a = (1.0, (k - 1.0) * norm, 0.0)
        sos.append((b, a))
    for j in range(n // 2):
        alpha_p = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * n))
        k2 = k * k
        norm = 1.0 / (1.0 + alpha_p * k + k2)
        if highpass:
            b = (norm, -2.0 * norm, norm)
        else:
            b = (k2 * norm, 2.0 * k2 * norm, k2 * norm)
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


def eval_sos_freq(sos, f, sr=48000.0):
    z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
    z2 = z1 * z1
    H = 1.0 + 0j
    for (b, a) in sos:
        num = b[0] + b[1] * z1 + b[2] * z2
        den = a[0] + a[1] * z1 + a[2] * z2
        H *= num / den
    return H


def eval_ir_freq(h, f, sr=48000.0):
    w = -2.0 * math.pi * f / sr
    # Horner / direct sum
    re = 0.0
    im = 0.0
    for n, x in enumerate(h):
        ang = w * n
        re += x * math.cos(ang)
        im += x * math.sin(ang)
    return complex(re, im)


def run_sos_f64(sos, x):
    y = list(x)
    for (b, a) in sos:
        z1 = z2 = 0.0
        out = []
        for xi in y:
            yi = b[0] * xi + z1
            z1 = b[1] * xi - a[1] * yi + z2
            z2 = b[2] * xi - a[2] * yi
            out.append(yi)
        y = out
    return y


def main():
    N = 4096
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    f_hi = float(params[4]["val"])
    print(f"Stock fc={fc!r}, f_hi={f_hi!r}")

    # 1. Inspect h_side for stock vs BP_Upper_Order=2,3,4,5,6
    print("\n=== 1. Check Pure Side IR for stock ===")
    h_stock = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    print("h_stock[0:10] =", [f"{x:.8f}" for x in h_stock[:10]])

    # Build candidate analytical SOS: LR8 HP(fc) + AP3(fc) + AP3(f_hi)
    hp_sos = butterworth_sos(fc, 4, True) * 2
    ap_lo = allpass_from_sos(butterworth_sos(fc, 3, True))
    ap_hi = allpass_from_sos(butterworth_sos(f_hi, 3, True))
    cand_sos = hp_sos + ap_lo + ap_hi
    x_imp = [1.0] + [0.0] * (N - 1)
    y_cand = run_sos_f64(cand_sos, x_imp)
    # Check delay 2, sign +1 or -1
    y_pos = [0.0, 0.0] + y_cand[:-2]
    y_neg = [0.0, 0.0] + [-v for v in y_cand[:-2]]
    diff_pos = max(abs(a - b) for a, b in zip(h_stock, y_pos))
    diff_neg = max(abs(a - b) for a, b in zip(h_stock, y_neg))
    print(f"LR8_HP(fc) + AP3(fc) + AP3(f_hi) delayed by 2: max_diff(+)={diff_pos:.3e}, max_diff(-)={diff_neg:.3e}")
    print("y_pos[0:10]   =", [f"{x:.8f}" for x in y_pos[:10]])
    print("y_neg[0:10]   =", [f"{x:.8f}" for x in y_neg[:10]])

    # Compare frequency responses of h_stock[2:] vs cand_sos!
    print("\n=== 2. Frequency response ratio h_stock[2:] / (LR8_HP * AP3_lo * AP3_hi) ===")
    for f in (50, 80, 100, 119.653, 150, 200, 300, 374.981, 500, 1000, 4000, 10000):
        H_ref = eval_ir_freq(h_stock[2:], f)
        H_cand = eval_sos_freq(cand_sos, f)
        rat = H_ref / H_cand
        mag_db = 20.0 * math.log10(max(1e-30, abs(rat)))
        ph_deg = math.degrees(cmath.phase(rat))
        print(f"  f={f:8.2f} Hz: |ref|={20*math.log10(max(1e-30,abs(H_ref))):+7.3f} dB, ratio={mag_db:+7.4f} dB, phase_diff={ph_deg:+8.4f} deg")

    # 3. Check what changes when p5 (BP_Upper_Order) = 2, 3, 4, 5, 6 and p6 (BP_Lower_Order) = 2, 3, 4, 5, 6
    print("\n=== 3. Sweep p5 (BP_Upper_Order) = 2, 3, 4, 5, 6 (with p3=4, p6=2) ===")
    for p5 in (2, 3, 4, 5, 6):
        h = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
            ("VirtBass", 3, 4.0), ("VirtBass", 5, float(p5)), ("VirtBass", 6, 2.0)
        ]), 2)[0]
        H1k = eval_ir_freq(h[2:], 1000.0)
        H375 = eval_ir_freq(h[2:], f_hi)
        H10k = eval_ir_freq(h[2:], 10000.0)
        print(f"  p5={p5}: h[0..5]={[round(x,6) for x in h[:6]]} | |H(375)|={abs(H375):.5f} ph={math.degrees(cmath.phase(H375)):+7.2f} | |H(1k)|={abs(H1k):.5f} ph={math.degrees(cmath.phase(H1k)):+7.2f} | |H(10k)|={abs(H10k):.5f} ph={math.degrees(cmath.phase(H10k)):+7.2f}")

    # 4. Also test simplest case: p3=4, p5=2, p6=2!
    print("\n=== 4. Simplest case: p3=4 (LR4 HP), p5=2 (AP1 hi), p6=2 (AP1 lo) ===")
    h_simp = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0)
    ]), 2)[0]
    hp4 = butterworth_sos(fc, 2, True) * 2
    ap1_lo = allpass_from_sos(butterworth_sos(fc, 1, True))
    ap1_hi = allpass_from_sos(butterworth_sos(f_hi, 1, True))
    y_simp = [0.0, 0.0] + run_sos_f64(hp4 + ap1_lo + ap1_hi, x_imp)[:-2]
    print(f"  h_simp[0:8]={[round(x,7) for x in h_simp[:8]]}")
    print(f"  y_simp[0:8]={[round(x,7) for x in y_simp[:8]]}")
    print(f"  max_diff(+)={max(abs(a-b) for a,b in zip(h_simp, y_simp)):.3e}, max_diff(-)={max(abs(a+b) for a,b in zip(h_simp, y_simp)):.3e}")

    # Wait! What if AP is ONLY 1st-order at f_hi, or what if ALLPASS IS DIFFERENT?
    for name, sos_try in [
        ("HP4 only", hp4),
        ("HP4 + AP1(fc)", hp4 + ap1_lo),
        ("HP4 + AP1(f_hi)", hp4 + ap1_hi),
        ("HP4 + AP1(fc) + AP1(f_hi)", hp4 + ap1_lo + ap1_hi),
        ("HP4 + AP2(fc) + AP2(f_hi)", hp4 + allpass_from_sos(butterworth_sos(fc, 2, True)) + allpass_from_sos(butterworth_sos(f_hi, 2, True))),
    ]:
        yt = [0.0, 0.0] + run_sos_f64(sos_try, x_imp)[:-2]
        dp = max(abs(a - b) for a, b in zip(h_simp, yt))
        dn = max(abs(a + b) for a, b in zip(h_simp, yt))
        print(f"  {name:28s}: max(+)={dp:.3e} max(-)={dn:.3e}")


if __name__ == "__main__":
    main()
