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


def check(name, fn, max_tot=20):
    tot = 0
    details = []
    for fc, (tb0, ta1, ta2) in TARGETS.items():
        b0, a1, a2 = fn(fc)
        d0 = ulp_diff(b0, tb0)
        d1 = ulp_diff(a1, ta1)
        d2 = ulp_diff(a2, ta2)
        tot += abs(d0) + abs(d1) + abs(d2)
        details.append(f"{int(fc)}:({d0:+d},{d1:+d},{d2:+d})")
    if tot <= max_tot:
        print(f"  [tot={tot:2d}] {name:46s} | " + " ".join(details))
    return tot


def main():
    sr = 48000.0
    sr_f = f32(sr)
    pi_f = f32(math.pi)
    s2 = math.sqrt(2.0)
    s2_f = f32(s2)

    # 1. Test LP-to-HP via f_lp = sr/2 - fc or 0.5f - fc/sr, or tan(pi/2 - pi*fc/sr)!
    for name, k_fn in [
        ("f32 1/tanf(pi*(0.5f - fc/sr))",       lambda fc: f32(1.0 / mp.libm.tanf(f32(pi_f * f32(f32(0.5) - f32(f32(fc) / sr_f)))))),
        ("f64 1/tan(pi*(0.5f - fc/sr))",        lambda fc: 1.0 / math.tan(math.pi * f32(f32(0.5) - f32(f32(fc) / sr_f)))),
        ("f32 tanf(pi*0.5f - pi*fc/sr) as cot", lambda fc: f32(1.0 / mp.libm.tanf(f32(f32(math.pi * 0.5) - f32(pi_f * f32(fc) / sr_f))))),
        ("f64 1/tan(f32(pi/2) - f32(pi*f/sr))", lambda fc: 1.0 / math.tan(f32(f32(math.pi * 0.5) - f32(pi_f * f32(fc) / sr_f)))),
        ("f32 sqrt((1-cosf(w))/(1+cosf(w)))",   lambda fc: mp.libm.sqrtf(f32(f32(1.0 - mp.libm.cosf(f32(2.0 * pi_f * f32(fc) / sr_f))) / f32(1.0 + mp.libm.cosf(f32(2.0 * pi_f * f32(fc) / sr_f)))))),
        ("f32 (1-cosf(w))/sinf(w)",             lambda fc: f32(f32(1.0 - mp.libm.cosf(f32(2.0 * pi_f * f32(fc) / sr_f))) / mp.libm.sinf(f32(2.0 * pi_f * f32(fc) / sr_f)))),
        ("f32 sinf(w)/(1+cosf(w))",             lambda fc: f32(mp.libm.sinf(f32(2.0 * pi_f * f32(fc) / sr_f)) / f32(1.0 + mp.libm.cosf(f32(2.0 * pi_f * f32(fc) / sr_f))))),
        # What if fc is passed in Hz and converted via normalized Nyquist: fn = fc / (sr/2), then LP at 1 - fn?
        ("f32 1/tanf(pi/2*(1-fn))",             lambda fc: f32(1.0 / mp.libm.tanf(f32(f32(math.pi * 0.5) * f32(1.0 - f32(f32(fc) / f32(24000.0))))))),
        ("f64 1/tan(pi/2*(1-f32(fc/24000)))",   lambda fc: 1.0 / math.tan(math.pi * 0.5 * f32(1.0 - f32(f32(fc) / f32(24000.0))))),
        # What about Constantinides LP->HP spectral transform on normalized Butterworth LP (fc_proto = 0.25*sr, i.e. K=1)!
        # Wait: for LP prototype at K=1 (fc = sr/4): H_lp(z) = (1 + 2z^-1 + z^-2) / (2+sqrt2 + 0*z^-1 + (2-sqrt2)*z^-2)
        # LP->HP transform: z^-1 -> -(z^-1 + alpha) / (1 + alpha*z^-1), where alpha = -cos(pi*fc/sr + pi/4)/cos(pi*fc/sr - pi/4) = (1-k)/(1+k)
    ]:
        def fn_f64(fc, kf=k_fn):
            k = kf(fc)
            d = 1.0 + s2 * k + k * k
            return f32(1.0 / d), f32(2.0 * (k * k - 1.0) / d), f32((1.0 - s2 * k + k * k) / d)
        def fn_f32(fc, kf=k_fn):
            k = f32(kf(fc))
            k2 = f32(k * k)
            sk = f32(s2_f * k)
            d = f32(f32(1.0 + sk) + k2)
            return f32(1.0 / d), f32(f32(2.0 * f32(k2 - 1.0)) / d), f32(f32(f32(1.0 - sk) + k2) / d)
        check("f64 " + name, fn_f64)
        check("f32 " + name, fn_f32)

    # 2. Test Constantinides LP->HP transform in f32!
    # alpha = -cos(w/2 + pi/4)/cos(w/2 - pi/4) or alpha = (1-k)/(1+k)
    for alpha_name, a_fn in [
        ("f32 (1-k)/(1+k)", lambda fc: f32(f32(1.0 - mp.libm.tanf(f32(pi_f * f32(fc) / sr_f))) / f32(1.0 + mp.libm.tanf(f32(pi_f * f32(fc) / sr_f))))),
        ("f32 cos(w/2+pi/4)/cos(w/2-pi/4)", lambda fc: f32(-mp.libm.cosf(f32(f32(pi_f * f32(fc) / sr_f) + f32(math.pi * 0.25))) / mp.libm.cosf(f32(f32(pi_f * f32(fc) / sr_f) - f32(math.pi * 0.25))))),
        ("f32 (cosf(w)-1)/sinf... -> tan(pi/4-w/2)", lambda fc: mp.libm.tanf(f32(f32(math.pi * 0.25) - f32(pi_f * f32(fc) / sr_f)))),
    ]:
        def fn_const(fc, af=a_fn):
            # H_lp(Z) at K=1: num = (1+Z)^2, den = (2+s2) + (2-s2)*Z^2
            # Z = -(z^-1 + a)/(1 + a*z^-1)
            # 1 + Z = (1-a)*(1 - z^-1)/(1 + a*z^-1)
            # den*(1+a*z^-1)^2 = (2+s2)*(1+a*z^-1)^2 + (2-s2)*(z^-1+a)^2
            a = af(fc)
            a2 = f32(a * a)
            c0 = f32(2.0 + s2_f)
            c2 = f32(2.0 - s2_f)
            d0 = f32(c0 + f32(c2 * a2))
            d1 = f32(f32(2.0 * a) * f32(c0 + c2))
            d2 = f32(f32(c0 * a2) + c2)
            # Wait: 1+Z has (1-a)^2 on numerator!
            num0 = f32(f32(1.0 - a) * f32(1.0 - a))
            return f32(num0 / d0), f32(-d1 / d0), f32(d2 / d0)
        # Oops sign of d1: (1+a*z)^2 has +2a*z, (z+a)^2 has +2a*z, wait Z = -(z+a)/(1+az) -> Z^2 = +(z+a)^2/(1+az)^2!
        # Wait if alpha = +(1-k)/(1+k) > 0, then Z = -(z+a)/(1+az) maps z=1 (DC) to Z=-1 (Nyquist) and z=-1 (Nyquist) to Z=+1 (DC)!
        # Let's check sign: for alpha ≈ +0.98, d1 = +8*a/d0 > 0, wait a1 should be -1.96 < 0! So Z = -(z-a)/(1-az) with a = (1-k)/(1+k)!
        def fn_const_ok(fc, af=a_fn):
            a = af(fc)
            a2 = f32(a * a)
            c0 = f32(2.0 + s2_f)
            c2 = f32(2.0 - s2_f)
            d0 = f32(c0 + f32(c2 * a2))
            d1 = f32(f32(-2.0 * a) * f32(c0 + c2))
            d2 = f32(f32(c0 * a2) + c2)
            num0 = f32(f32(1.0 + a) * f32(1.0 + a))
            return f32(num0 / d0), f32(d1 / d0), f32(d2 / d0)
        check("const_f32 " + alpha_name, fn_const_ok)

    # 3. WAIT A SECOND! What about Apple's CoreAudio / AudioDSP Biquad using:
    #    a) `f_c` passed as float32, `k` computed via `tan` vs `2*pi*f/sr`, OR
    #    b) **STATE-VARIABLE / DIGITAL BUTTERWORTH / ZOLZER / AUDIOKIT / APPLE'S `CABiquad` / `DSPKernel`**?
    #    Wait: CHECK `AudioDSP` formula: what if `Q = 0.70710678f` (or `1/sqrt(2)`), AND look at `b0, a1, a2` for `fc=20, 50, 100, 200`!
    #    Let's compute the IMPLIED `k_eff` from `b0_tgt`, `a1_tgt`, `a2_tgt` separately!
    print("\n=== Implied k_eff from each of (b0, a1, a2) individually! ===")
    for fc, (tb0, ta1, ta2) in TARGETS.items():
        b0 = struct.unpack("f", struct.pack("I", tb0))[0]
        a1 = struct.unpack("f", struct.pack("I", ta1))[0]
        a2 = struct.unpack("f", struct.pack("I", ta2))[0]
        k_true = math.tan(math.pi * fc / sr)
        # Solve 1/(1 + s2*k + k^2) = b0 => k^2 + s2*k + (1 - 1/b0) = 0
        k_b0 = (-s2 + math.sqrt(s2 * s2 - 4.0 * (1.0 - 1.0 / b0))) / 2.0
        # Solve 2*(k^2 - 1)/(1 + s2*k + k^2) = a1 => (2-a1)*k^2 - s2*a1*k - (2+a1) = 0
        k_a1 = (s2 * a1 + math.sqrt((s2 * a1) ** 2 + 4.0 * (2.0 - a1) * (2.0 + a1))) / (2.0 * (2.0 - a1))
        # Solve (1 - s2*k + k^2)/(1 + s2*k + k^2) = a2 => (1-a2)*k^2 - s2*(1+a2)*k + (1-a2) = 0
        disc = (s2 * (1.0 + a2)) ** 2 - 4.0 * (1.0 - a2) ** 2
        k_a2 = (s2 * (1.0 + a2) - math.sqrt(disc)) / (2.0 * (1.0 - a2))
        print(f"  fc={fc:5.1f}: k_true={k_true:.10f} | dk_b0={k_b0-k_true:+.3e} | dk_a1={k_a1-k_true:+.3e} | dk_a2={k_a2-k_true:+.3e}")


if __name__ == "__main__":
    main()
