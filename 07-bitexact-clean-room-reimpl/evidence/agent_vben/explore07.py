import array
import cmath
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def f32(x):
    return ctypes.c_float(x).value


def f32_hex(x):
    return hex(struct.unpack("I", struct.pack("f", float(x)))[0])


def poly_mul(p, q):
    out = [0.0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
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


def eval_ir_freq(h, f, sr=48000.0):
    w = -2.0 * math.pi * f / sr
    re = im = 0.0
    for n, x in enumerate(h):
        ang = w * n
        re += x * math.cos(ang)
        im += x * math.sin(ang)
    return complex(re, im)


def eval_poly_z(p, z):
    acc = 0.0 + 0j
    zp = 1.0 + 0j
    for c in p:
        acc += c * zp
        zp *= z
    return acc


def main():
    N = 4096
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0

    fc = 200.0
    f_hi = 400.0

    print("=== 1. Check p3=4, p5=2, p6=2 at fc=200, f_hi=400 ===")
    h_22 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, f_hi), ("VirtBass", 5, 2.0), ("VirtBass", 6, 2.0),
    ]), 2)[0]

    hp_sos = butterworth_sos(fc, 2, True) * 2
    ap_lo_sos = butterworth_sos(fc, 1, True)
    ap_hi_sos = butterworth_sos(f_hi, 1, True)
    exp_poly = [1.0]
    exp_num = [1.0]
    for b, a in hp_sos:
        exp_poly = poly_mul(exp_poly, [1.0, a[1], a[2]])
        exp_num = poly_mul(exp_num, [b[0], b[1], b[2]])
    for b, a in ap_lo_sos + ap_hi_sos:
        exp_poly = poly_mul(exp_poly, [1.0, a[1]])
        exp_num = poly_mul(exp_num, [a[1], 1.0])

    # Convolve h_22[2:300] with exp_poly -> if poles match, b_est[7:] == 0!
    h_sub = list(h_22[2:300])
    b_est = poly_mul(h_sub, exp_poly)[:200]
    print("  exp_num vs b_est[0:7]:")
    for i in range(len(exp_num)):
        print(f"    [{i}] exp={exp_num[i]:+.10f}  got={b_est[i]:+.10f}  diff={b_est[i]-exp_num[i]:+.3e}")
    print("  b_est[7:15] =", [f"{x:+.3e}" for x in b_est[7:15]])
    print("  max |b_est[7:200]| =", f"{max(abs(x) for x in b_est[7:200]):.3e}")

    print("\n=== 2. Check p3=4, p5=4, p6=4 at fc=200, f_hi=400 (zero latency!) ===")
    h_44 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, f_hi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    ap2_lo = butterworth_sos(fc, 2, True)
    ap2_hi = butterworth_sos(f_hi, 2, True)
    exp_poly44 = [1.0]
    exp_num44 = [1.0]
    for b, a in hp_sos:
        exp_poly44 = poly_mul(exp_poly44, [1.0, a[1], a[2]])
        exp_num44 = poly_mul(exp_num44, [b[0], b[1], b[2]])
    for b, a in ap2_lo + ap2_hi:
        exp_poly44 = poly_mul(exp_poly44, [1.0, a[1], a[2]])
        exp_num44 = poly_mul(exp_num44, [a[2], a[1], 1.0])
    b_est44 = poly_mul(list(h_44[:300]), exp_poly44)[:200]
    print("  exp_num44 vs b_est44[0:9]:")
    for i in range(len(exp_num44)):
        print(f"    [{i}] exp={exp_num44[i]:+.10f}  got={b_est44[i]:+.10f}  diff={b_est44[i]-exp_num44[i]:+.3e}")
    print("  max |b_est44[9:200]| =", f"{max(abs(x) for x in b_est44[9:200]):.3e}")

    print("\n=== 3. Check frequency response ratio for h_22[2:] and h_44 ===")
    for label, h_sig, num_e, den_e in [("h_22[2:]", h_22[2:], exp_num, exp_poly), ("h_44", h_44, exp_num44, exp_poly44)]:
        print(f"  --- {label} ---")
        for f_chk in (100, 200, 300, 400, 1000, 5000, 15000):
            H_r = eval_ir_freq(h_sig, f_chk)
            z = cmath.exp(-1j * 2.0 * math.pi * f_chk / 48000.0)
            H_e = eval_poly_z(num_e, z) / eval_poly_z(den_e, z)
            rat = H_r / H_e
            print(f"    f={f_chk:6d} Hz: |ref/exp|={abs(rat):.9f} ({20*math.log10(abs(rat)):+.6f} dB) ph={math.degrees(cmath.phase(rat)):+.6f} deg")

    print("\n=== 4. Check h_22[2] and h_44[0] vs exact product of b0s ===")
    k_lo = math.tan(math.pi * fc / 48000.0)
    k_hi = math.tan(math.pi * f_hi / 48000.0)
    b0_hp = 1.0 / (1.0 + math.sqrt(2.0) * k_lo + k_lo * k_lo)
    a1_lo = (k_lo - 1.0) / (k_lo + 1.0)
    a1_hi = (k_hi - 1.0) / (k_hi + 1.0)
    a2_lo = (1.0 - math.sqrt(2.0) * k_lo + k_lo * k_lo) / (1.0 + math.sqrt(2.0) * k_lo + k_lo * k_lo)
    a2_hi = (1.0 - math.sqrt(2.0) * k_hi + k_hi * k_hi) / (1.0 + math.sqrt(2.0) * k_hi + k_hi * k_hi)
    print(f"  h_22[2] oracle = {h_22[2]:.10f} ({f32_hex(h_22[2])}) vs f64 = {b0_hp*b0_hp*a1_lo*a1_hi:.10f} ({f32_hex(b0_hp*b0_hp*a1_lo*a1_hi)})")
    print(f"  h_44[0] oracle = {h_44[0]:.10f} ({f32_hex(h_44[0])}) vs f64 = {b0_hp*b0_hp*a2_lo*a2_hi:.10f} ({f32_hex(b0_hp*b0_hp*a2_lo*a2_hi)})")

    # WAIT: What about ratio of h_44 vs h_22? Notice diff in b_est[0] was positive or negative?
    # Let's check exact difference in k_lo and k_hi!
    # Wait: what if VirtBass uses a DIFFERENT fc (e.g. float32 fc, or slightly different tan/sin/cos)?
    # Check at fc=230, f_hi=500 AND fc=20, f_hi=20!
    print("\n=== 5. Sweep (fc, f_hi) on p3=4, p5=4, p6=4 and compare h[0] vs expected ===")
    for fc_t, fhi_t in [(20.0, 20.0), (50.0, 50.0), (100.0, 100.0), (200.0, 200.0), (230.0, 500.0)]:
        ht = oracle.deinterleave(oracle.run_box("VirtBass", imp_side[:256 * 2], block_size=512, overrides=[
            ("VirtBass", 2, fc_t), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, fhi_t), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        kl = math.tan(math.pi * fc_t / 48000.0)
        kh = math.tan(math.pi * fhi_t / 48000.0)
        b0 = 1.0 / (1.0 + math.sqrt(2.0) * kl + kl * kl)
        a2l = (1.0 - math.sqrt(2.0) * kl + kl * kl) / (1.0 + math.sqrt(2.0) * kl + kl * kl)
        a2h = (1.0 - math.sqrt(2.0) * kh + kh * kh) / (1.0 + math.sqrt(2.0) * kh + kh * kh)
        exp0 = b0 * b0 * a2l * a2h
        print(f"  fc={fc_t:5.1f} fhi={fhi_t:5.1f}: oracle={ht[0]:.10f} ({f32_hex(ht[0])}) exp={exp0:.10f} ({f32_hex(exp0)}) diff={ht[0]-exp0:+.3e}")


if __name__ == "__main__":
    main()
