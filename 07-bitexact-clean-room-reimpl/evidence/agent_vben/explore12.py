import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import mac_primitives as mp

TARGETS = {
    200.0: (0x3f7b4df3, 0xbffb42ee, 0x3f76b1f6),
    100.0: (0x3f7da433, 0xbffda16a, 0x3f7b4df4),
     50.0: (0x3f7ed168, 0xbffed0b5, 0x3f7da433),
     20.0: (0x3f7f86cd, 0xbfff86af, 0x3f7f0dcf),
}


def f32(x):
    return ctypes.c_float(x).value


def u32(x):
    return struct.unpack("I", struct.pack("f", float(x)))[0]


def ulp_diff(a, target_u):
    ua = u32(a)
    if (ua >> 31) != (target_u >> 31):
        return 999999
    return ua - target_u


def check(name, fn):
    tot = 0
    details = []
    for fc, (tb0, ta1, ta2) in TARGETS.items():
        b0, a1, a2 = fn(fc)
        d0 = ulp_diff(b0, tb0)
        d1 = ulp_diff(a1, ta1)
        d2 = ulp_diff(a2, ta2)
        tot += abs(d0) + abs(d1) + abs(d2)
        details.append(f"{int(fc)}:({d0:+d},{d1:+d},{d2:+d})")
    if tot <= 12:
        print(f"  [tot={tot:2d}] {name:42s} | " + " ".join(details))
    return tot


def main():
    sr = 48000.0
    sr_f = f32(sr)
    pi_f = f32(math.pi)
    s2 = math.sqrt(2.0)
    s2_f = f32(s2)

    # First print exact f64 reference diffs
    def ref_f64(fc):
        k = math.tan(math.pi * fc / sr)
        d = 1.0 + s2 * k + k * k
        return 1.0 / d, 2.0 * (k * k - 1.0) / d, (1.0 - s2 * k + k * k) / d
    check("ref_f64 tan", ref_f64)

    # Try pure f32 formulas (with tanf, sinf/cosf, cot, etc.)
    def f32_tan_div(fc):
        k = mp.libm.tanf(f32(f32(pi_f * f32(fc)) / sr_f))
        k2 = f32(k * k)
        sk = f32(s2_f * k)
        d = f32(f32(1.0 + sk) + k2)
        return f32(1.0 / d), f32(f32(2.0 * f32(k2 - 1.0)) / d), f32(f32(f32(1.0 - sk) + k2) / d)
    check("f32 tan div", f32_tan_div)

    def f32_tan_mul(fc):
        k = mp.libm.tanf(f32(f32(pi_f * f32(fc)) / sr_f))
        k2 = f32(k * k)
        sk = f32(s2_f * k)
        inv = f32(1.0 / f32(f32(1.0 + sk) + k2))
        return inv, f32(f32(2.0 * f32(k2 - 1.0)) * inv), f32(f32(f32(1.0 - sk) + k2) * inv)
    check("f32 tan inv_mul", f32_tan_mul)

    # Cotangent c = 1/tanf(pi*fc/sr) — multiple evaluation orders!
    for c_name, c_fn in [
        ("1/tanf(pi*f/sr)", lambda fc: f32(1.0 / mp.libm.tanf(f32(f32(pi_f * f32(fc)) / sr_f)))),
        ("1/tanf(f*pi/sr)", lambda fc: f32(1.0 / mp.libm.tanf(f32(f32(fc) * f32(pi_f / sr_f))))),
        ("cosf/sinf",       lambda fc: f32(mp.libm.cosf(f32(pi_f * f32(fc) / sr_f)) / mp.libm.sinf(f32(pi_f * f32(fc) / sr_f)))),
        ("f64 cot->f32",    lambda fc: f32(1.0 / math.tan(math.pi * fc / sr))),
        ("tanf(pi/2-x)",    lambda fc: mp.libm.tanf(f32(f32(math.pi * 0.5) - f32(pi_f * f32(fc) / sr_f)))),
    ]:
        for use_mul in (False, True):
            for order_d in (0, 1):
                def fn(fc, cf=c_fn, um=use_mul, od=order_d):
                    c = cf(fc)
                    c2 = f32(c * c)
                    sc = f32(s2_f * c)
                    if od == 0:
                        d = f32(f32(1.0 + sc) + c2)
                        n2 = f32(f32(1.0 - sc) + c2)
                    else:
                        d = f32(f32(c2 + sc) + 1.0)
                        n2 = f32(f32(c2 - sc) + 1.0)
                    if um:
                        inv = f32(1.0 / d)
                        return f32(c2 * inv), f32(f32(2.0 * f32(1.0 - c2)) * inv), f32(n2 * inv)
                    else:
                        return f32(c2 / d), f32(f32(2.0 * f32(1.0 - c2)) / d), f32(n2 / d)
                check(f"cot({c_name}) mul={int(use_mul)} od={order_d}", fn)

    # RBJ in f32!
    for w_name, w_fn in [
        ("2*pi*f/sr", lambda fc: f32(f32(f32(2.0 * pi_f) * f32(fc)) / sr_f)),
        ("f*(2*pi/sr)", lambda fc: f32(f32(fc) * f32(2.0 * math.pi / sr))),
        ("f64 w->f32", lambda fc: f32(2.0 * math.pi * fc / sr)),
    ]:
        for use_mul in (False, True):
            def fn_rbj(fc, wf=w_fn, um=use_mul):
                w = wf(fc)
                cs = mp.libm.cosf(w)
                sn = mp.libm.sinf(w)
                alpha = f32(sn / s2_f)
                a0 = f32(1.0 + alpha)
                if um:
                    inv = f32(1.0 / a0)
                    return f32(f32(f32(1.0 + cs) * f32(0.5)) * inv), f32(f32(-2.0 * cs) * inv), f32(f32(1.0 - alpha) * inv)
                else:
                    return f32(f32(f32(1.0 + cs) * f32(0.5)) / a0), f32(f32(-2.0 * cs) / a0), f32(f32(1.0 - alpha) / a0)
            check(f"rbj({w_name}) mul={int(use_mul)}", fn_rbj)

    # WAIT: What about standard digital filter design using s-plane analog prototype -> bilinear transform in f32?!
    # Analog LP prototype for Butt2: H(s) = 1 / (s^2 + sqrt2*s + 1), HP: s -> wc / s => H(s) = s^2 / (s^2 + sqrt2*wc*s + wc^2)
    # Bilinear s = 2*fs*(1 - z^-1)/(1 + z^-1), prewarped wc = 2*fs*tan(pi*fc/fs)
    for use_f32 in (True, False):
        def fn_bilin_s(fc, u32=use_f32):
            if u32:
                K = f32(2.0 * sr_f)
                wc = f32(K * mp.libm.tanf(f32(pi_f * f32(fc) / sr_f)))
                K2 = f32(K * K)
                wc2 = f32(wc * wc)
                mid = f32(f32(s2_f * wc) * K)
                a0 = f32(f32(K2 + mid) + wc2)
                return f32(K2 / a0), f32(f32(2.0 * f32(wc2 - K2)) / a0), f32(f32(f32(K2 - mid) + wc2) / a0)
            else:
                K = 2.0 * sr
                wc = K * math.tan(math.pi * fc / sr)
                K2 = K * K
                wc2 = wc * wc
                mid = s2 * wc * K
                a0 = K2 + mid + wc2
                return f32(K2 / a0), f32(2.0 * (wc2 - K2) / a0), f32((K2 - mid + wc2) / a0)
        check(f"bilin_s(K=2fs) f32={u32}", fn_bilin_s)

    # What about bilinear s = 2*(1-z^-1)/(1+z^-1) with wc = 2*tan(pi*fc/fs)?
    def fn_bilin_2(fc):
        wc = f32(2.0 * mp.libm.tanf(f32(pi_f * f32(fc) / sr_f)))
        wc2 = f32(wc * wc)
        mid = f32(f32(s2_f * wc) * f32(2.0))
        a0 = f32(f32(4.0 + mid) + wc2)
        return f32(4.0 / a0), f32(f32(2.0 * f32(wc2 - 4.0)) / a0), f32(f32(f32(4.0 - mid) + wc2) / a0)
    check("bilin_s(K=2) f32", fn_bilin_2)

    # What about 2*sin(pi/4) in f32 vs sqrtf(2) vs 1/Q?
    # Note: for order=2, j=0: theta = pi/4, 2*sin(pi/4) = 2*0.70710677 = 1.41421354 (same as sqrtf(2))
    # What about 2*cos(pi/4)?
    # WAIT: What about Z-plane pole-zero bilinear transformation (e.g. scipy/MATLAB `butter` / `bilinear` / AudioDSP)?
    # Analog LP pole p_k = exp(j * pi * (2k + n + 1) / (2n)) -> LP2HP: p_hp = wc / p_k -> bilinear: z_p = (1 + p_hp/2) / (1 - p_hp/2)
    # Wait: in HP, z_zero = +1 (double), z_pole = (1 + p) / (1 - p), gain at Nyquist (z=-1) = 1:
    # H(-1) = b0 * (1 - (-2) + 1) / (1 - a1 + a2) = 4*b0 / (1 - a1 + a2) = 1 => b0 = (1 - a1 + a2) / 4!!
    # WAIT A SECOND!! CHECK THAT!!
    # Earlier I computed (1 - a1 + a2)/4 in my head and got 0.98165826 vs 0.98165816!
    # Wait: what is (1 - a1 + a2)/4 vs (1 + a1 + a2) vs b0 from z_p?! Let's print the EXACT values of target b0, a1, a2 vs f64!
    print("\n=== Detailed inspection of target (b0, a1, a2) vs f64 ===")
    for fc, (tb0, ta1, ta2) in TARGETS.items():
        b0_t = struct.unpack("f", struct.pack("I", tb0))[0]
        a1_t = struct.unpack("f", struct.pack("I", ta1))[0]
        a2_t = struct.unpack("f", struct.pack("I", ta2))[0]
        b0_64, a1_64, a2_64 = ref_f64(fc)
        nyq_g = (4.0 * b0_t) / (1.0 - a1_t + a2_t)
        print(f"  fc={fc:5.1f}:")
        print(f"    b0: tgt={b0_t:.10f} ({hex(tb0)}) f64={b0_64:.10f} ({hex(u32(b0_64))}) ulp={tb0 - u32(b0_64):+d}")
        print(f"    a1: tgt={a1_t:.10f} ({hex(ta1)}) f64={a1_64:.10f} ({hex(u32(a1_64))}) ulp={ta1 - u32(a1_64):+d}")
        print(f"    a2: tgt={a2_t:.10f} ({hex(ta2)}) f64={a2_64:.10f} ({hex(u32(a2_64))}) ulp={ta2 - u32(a2_64):+d}")
        print(f"    H(-1) = 4*b0/(1-a1+a2) = {nyq_g:.10f}")


if __name__ == "__main__":
    main()
