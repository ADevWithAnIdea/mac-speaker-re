import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    if err == 0.0:
        return float("inf")
    return 10.0 * math.log10(np.sum(b ** 2) / err)


def run_m2_oracle(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        inter[2 * i] = x_mono[i]
        inter[2 * i + 1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def run_t3_c(x_arr, sos, bs):
    n = len(x_arr)
    flat = array.array("f")
    for s in sos:
        flat.extend([f32(v) for v in s])
    out = array.array("f", [0.0] * n)
    c_in = (ctypes.c_float * n).from_buffer(x_arr)
    c_out = (ctypes.c_float * n).from_buffer(out)
    c_s = (ctypes.c_float * len(flat)).from_buffer(flat)
    lib_bq.run_t3_cascade(c_s, len(sos), c_in, c_out, n, bs)
    return out


def run_hai_model(x_mono, sos_ai, fc=230.0, p3=4, bs=1, pre6=True):
    n = len(x_mono)
    lp = butt_lp_exact(fc, p3 // 2) * 2
    yl = run_t3_c(array.array("f", x_mono), lp, bs)
    up = array.array("f", [0.0] * n)
    for i in range(0, n, 6):
        up[i] = f32(6.0 * yl[i]) if pre6 else yl[i]
    out = run_t3_c(up, sos_ai, bs)
    if not pre6:
        for i in range(n):
            out[i] = f32(6.0 * out[i])
    return np.array(out, dtype=np.float32)


def antoni_analog(n=7, rp=1.0, rs=100.0, prec="f64", q_terms=8, use_naive_u=True):
    if prec == "f64":
        ep = math.sqrt(10.0 ** (rp / 10.0) - 1.0)
        es = math.sqrt(10.0 ** (rs / 10.0) - 1.0)
        k1 = ep / es
        k1p = math.sqrt(1.0 - k1 * k1)
        sk1p = math.sqrt(k1p)
        u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p)) if use_naive_u else (k1 * k1) / (2.0 * (1.0 + k1p) * (1.0 + sk1p) ** 2)
        q1 = u1 + 2.0 * u1**5 + 15.0 * u1**9 + 150.0 * u1**13
        q = q1 ** (1.0 / n)
        num_k = sum(q ** (m * (m + 1)) for m in range(q_terms))
        den_k = 1.0 + 2.0 * sum(q ** (m * m) for m in range(1, q_terms + 1))
        k = 4.0 * math.sqrt(q) * ((num_k / den_k) ** 2)
        D = 10.0 ** (rp / 20.0)
        lam = math.log((D + 1.0) / (D - 1.0)) / (2.0 * n)
        s_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * lam) for m in range(q_terms))
        s_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * lam) for m in range(1, q_terms + 1))
        s0 = abs(2.0 * (q ** 0.25) * s_num / s_den)
        W = math.sqrt((1.0 + k * s0 * s0) * (1.0 + s0 * s0 / k))
        sk = math.sqrt(k)
        p0 = s0 / sk
        secs = []
        for i in range(1, (n - 1) // 2 + 1):
            ang = i * math.pi / n
            o_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * ang) for m in range(q_terms))
            o_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * ang) for m in range(1, q_terms + 1))
            om = 2.0 * (q ** 0.25) * o_num / o_den
            V = math.sqrt((1.0 - k * om * om) * (1.0 - om * om / k))
            dp = 1.0 + (s0 * om) ** 2
            sr = (s0 * V) / dp / sk
            si = (om * W) / dp / sk
            wz = (1.0 / om) / sk
            secs.append((sr, si, wz))
        return p0, secs
    else:
        # Full float32 Antoniou
        ep = f32(math.sqrt(f32(f32(10.0 ** (rp / 10.0)) - 1.0)))
        es = f32(math.sqrt(f32(f32(10.0 ** (rs / 10.0)) - 1.0)))
        k1 = f32(ep / es)
        # Note: in f32, 1 - k1^2 underflows to 1.0! So k1p must be f64 up to q, then f32?
        # Let's do f64 up to q, k, s0, om -> f32 for sr, si, wz!
        p0, secs = antoni_analog(n, rp, rs, "f64", q_terms, use_naive_u)
        return f32(p0), [(f32(sr), f32(si), f32(wz)) for (sr, si, wz) in secs]


def blt_sections(p0, secs, fp=2000.0, fs=48000.0, mode="f64", gain_mode="on_s0"):
    wa_d = math.tan(math.pi * fp / fs)
    wa_f = f32(wa_d)
    sos = []
    if mode == "f64":
        p0w = p0 * wa_d
        a1 = (p0w - 1.0) / (p0w + 1.0)
        b0 = p0w / (p0w + 1.0)
        sos.append([b0, b0, 0.0, a1, 0.0])
        for sr, si, wz in secs:
            srw, siw, wzw = sr * wa_d, si * wa_d, wz * wa_d
            c0 = srw * srw + siw * siw
            c1 = 2.0 * srw
            w2 = wzw * wzw
            den = 1.0 + c1 + c0
            a1 = 2.0 * (c0 - 1.0) / den
            a2 = (1.0 - c1 + c0) / den
            b1 = 2.0 * (w2 - 1.0) / (w2 + 1.0)
            g = (c0 / w2) * ((w2 + 1.0) / den)
            sos.append([g, g * b1, g, a1, a2])
    elif mode == "f32_s_to_z":
        p0w = f32(f32(p0) * wa_f)
        zp0 = f32(f32(1.0 - p0w) / f32(1.0 + p0w))
        a1 = f32(-zp0)
        b0 = f32(f32(1.0 + a1) * 0.5)
        sos.append([b0, b0, 0.0, a1, 0.0])
        for sr, si, wz in secs:
            srw = f32(f32(sr) * wa_f)
            siw = f32(f32(si) * wa_f)
            wzw = f32(f32(wz) * wa_f)
            re_n = f32(1.0 - srw)
            re_d = f32(1.0 + srw)
            denom = f32(f32(re_d * re_d) + f32(siw * siw))
            zp_re = f32(f32(f32(re_n * re_d) - f32(siw * siw)) / denom)
            zp_im = f32(f32(f32(siw * re_d) + f32(re_n * siw)) / denom)
            a1 = f32(-2.0 * zp_re)
            a2 = f32(f32(zp_re * zp_re) + f32(zp_im * zp_im))
            w2 = f32(wzw * wzw)
            zz_re = f32(f32(1.0 - w2) / f32(1.0 + w2))
            b1 = f32(-2.0 * zz_re)
            g = f32(f32(f32(1.0 + a1) + a2) / f32(2.0 + b1))
            sos.append([g, f32(g * b1), g, a1, a2])
    elif mode == "f32_s_to_z_2fs":
        c2 = f32(2.0 * fs)
        wp = f32(c2 * wa_f)
        p0w = f32(f32(p0) * wp)
        zp0 = f32(f32(c2 - p0w) / f32(c2 + p0w))
        a1 = f32(-zp0)
        b0 = f32(f32(1.0 + a1) * 0.5)
        sos.append([b0, b0, 0.0, a1, 0.0])
        for sr, si, wz in secs:
            srw = f32(f32(sr) * wp)
            siw = f32(f32(si) * wp)
            wzw = f32(f32(wz) * wp)
            re_n = f32(c2 - srw)
            re_d = f32(c2 + srw)
            denom = f32(f32(re_d * re_d) + f32(siw * siw))
            zp_re = f32(f32(f32(re_n * re_d) - f32(siw * siw)) / denom)
            zp_im = f32(f32(f32(siw * re_d) + f32(re_n * siw)) / denom)
            a1 = f32(-2.0 * zp_re)
            a2 = f32(f32(zp_re * zp_re) + f32(zp_im * zp_im))
            w2 = f32(wzw * wzw)
            c22 = f32(c2 * c2)
            zz_re = f32(f32(c22 - w2) / f32(c22 + w2))
            b1 = f32(-2.0 * zz_re)
            g = f32(f32(f32(1.0 + a1) + a2) / f32(2.0 + b1))
            sos.append([g, f32(g * b1), g, a1, a2])
    elif mode == "f32_s_to_z_tanf":
        wa_t = libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(fp) / f32(fs))))
        p0w = f32(f32(p0) * wa_t)
        zp0 = f32(f32(1.0 - p0w) / f32(1.0 + p0w))
        a1 = f32(-zp0)
        b0 = f32(f32(1.0 + a1) * 0.5)
        sos.append([b0, b0, 0.0, a1, 0.0])
        for sr, si, wz in secs:
            srw = f32(f32(sr) * wa_t)
            siw = f32(f32(si) * wa_t)
            wzw = f32(f32(wz) * wa_t)
            re_n = f32(1.0 - srw)
            re_d = f32(1.0 + srw)
            denom = f32(f32(re_d * re_d) + f32(siw * siw))
            zp_re = f32(f32(f32(re_n * re_d) - f32(siw * siw)) / denom)
            zp_im = f32(f32(f32(siw * re_d) + f32(re_n * siw)) / denom)
            a1 = f32(-2.0 * zp_re)
            a2 = f32(f32(zp_re * zp_re) + f32(zp_im * zp_im))
            w2 = f32(wzw * wzw)
            zz_re = f32(f32(1.0 - w2) / f32(1.0 + w2))
            b1 = f32(-2.0 * zz_re)
            g = f32(f32(f32(1.0 + a1) + a2) / f32(2.0 + b1))
            sos.append([g, f32(g * b1), g, a1, a2])

    # Order [s2, s3, s1, s0]
    order = [2, 3, 1, 0]
    if gain_mode == "on_s0":
        g_tot = 1.0
        for s in sos:
            g_tot *= s[0]
        out = []
        for idx in order:
            s = sos[idx]
            if idx == 0:
                g = f32(g_tot)
                out.append((g, g, 0.0, f32(s[3]), 0.0))
            else:
                b1n = f32(s[1] / s[0])
                out.append((1.0, b1n, 1.0, f32(s[3]), f32(s[4])))
        return out
    elif gain_mode == "unity_dc":
        return [tuple(f32(v) for v in sos[idx]) for idx in order]


def main():
    p0, secs = antoni_analog(7, 1.0, 100.0, "f64", q_terms=8, use_naive_u=True)
    # Test stimuli: impulse (N=256) and white noise (N=8192) at fc=230, p3=4, bs=1 and bs=512
    imp = [0.0] * 256; imp[0] = 1.0
    rng = np.random.default_rng(123)
    wn = [f32(float(v)) for v in rng.standard_normal(8192) * 0.25]

    ora_imp1 = run_m2_oracle(imp, fc=230.0, p3=4.0, bs=1)
    ora_imp512 = run_m2_oracle(imp, fc=230.0, p3=4.0, bs=512)
    ora_wn1 = run_m2_oracle(wn, fc=230.0, p3=4.0, bs=1)
    ora_wn512 = run_m2_oracle(wn, fc=230.0, p3=4.0, bs=512)

    print("=== 1. Test BLT precision modes on impulse (bs=1, 512) and white noise (bs=1, 512) ===")
    for mode in ["f64", "f32_s_to_z", "f32_s_to_z_2fs", "f32_s_to_z_tanf"]:
        for gm in ["on_s0", "unity_dc"]:
            sos = blt_sections(p0, secs, mode=mode, gain_mode=gm)
            m_i1 = run_hai_model(imp, sos, bs=1)
            m_i5 = run_hai_model(imp, sos, bs=512)
            m_w1 = run_hai_model(wn, sos, bs=1)
            m_w5 = run_hai_model(wn, sos, bs=512)
            print(
                f"  {mode:16s} {gm:8s} | imp1={snr_db(m_i1, ora_imp1):7.2f} imp512={snr_db(m_i5, ora_imp512):7.2f} "
                f"| wn1={snr_db(m_w1, ora_wn1):7.2f} wn512={snr_db(m_w5, ora_wn512):7.2f}"
            )

    # 2. Check our reference f64 poles vs f64-exact-pole optimization on ora_imp1 (bs=1)!
    # Use scipy.optimize.least_squares in float64 to fit exact continuous poles/zeros of H_AI to ora_imp1!
    print("\n=== 2. High-precision f64 fit of H_AI sections directly to ora_imp1 (bs=1) ===")
    from scipy.optimize import least_squares
    from scipy.signal import sosfilt
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl = np.array(run_t3_c(array.array("f", imp), lp4, 1), dtype=np.float64)
    up = np.zeros(256, dtype=np.float64)
    up[::6] = 6.0 * yl[::6]

    _, sd_ref = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    # Parameterize: [g_tot, a1_0, b1_1, a1_1, a2_1, b1_2, a1_2, a2_2, b1_3, a1_3, a2_3]
    g0 = math.prod(s[0] for s in sd_ref)
    p_init = np.array([
        g0, sd_ref[0][3],
        sd_ref[1][1]/sd_ref[1][0], sd_ref[1][3], sd_ref[1][4],
        sd_ref[2][1]/sd_ref[2][0], sd_ref[2][3], sd_ref[2][4],
        sd_ref[3][1]/sd_ref[3][0], sd_ref[3][3], sd_ref[3][4],
    ], dtype=np.float64)

    def resid(p):
        sos_d = np.array([
            [p[0], p[0], 0.0, 1.0, p[1], 0.0],
            [1.0, p[2], 1.0, 1.0, p[3], p[4]],
            [1.0, p[5], 1.0, 1.0, p[6], p[7]],
            [1.0, p[8], 1.0, 1.0, p[9], p[10]],
        ], dtype=np.float64)
        y = sosfilt(sos_d, up)
        return (y - ora_imp1.astype(np.float64)) * 1e6

    res = least_squares(resid, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=2000)
    pf = res.x
    names = ["g_tot", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]
    print(f"  f64 fit residual SNR = {snr_db(ora_imp1.astype(np.float64) + res.fun * 1e-6, ora_imp1):7.2f} dB (init SNR = {snr_db(ora_imp1.astype(np.float64) + resid(p_init) * 1e-6, ora_imp1):7.2f} dB)")
    for nm, v0, vf in zip(names, p_init, pf):
        # Compute ULP difference in float32
        u0 = struct.unpack("<i", struct.pack("<f", f32(v0)))[0]
        uf = struct.unpack("<i", struct.pack("<f", f32(vf)))[0]
        # Exact continuous ULP offset relative to f32(v0):
        step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
        du_cont = (vf - f32(v0)) / step
        print(f"    {nm:6s}: ref={v0:+.10e} ({f32hex(v0)}) | fit={vf:+.10e} ({f32hex(vf)}) | delta_f32_ulp={du_cont:+7.2f}")

    # Also fit on white noise ora_wn1 (8192 samples!) to beat float32 impulse noise by sqrt(32)!
    print("\n=== 3. High-precision f64 fit of H_AI directly to ora_wn1 (N=8192, bs=1) ===")
    yl_w = np.array(run_t3_c(array.array("f", wn), lp4, 1), dtype=np.float64)
    up_w = np.zeros(len(wn), dtype=np.float64)
    up_w[::6] = 6.0 * yl_w[::6]

    def resid_w(p):
        sos_d = np.array([
            [p[0], p[0], 0.0, 1.0, p[1], 0.0],
            [1.0, p[2], 1.0, 1.0, p[3], p[4]],
            [1.0, p[5], 1.0, 1.0, p[6], p[7]],
            [1.0, p[8], 1.0, 1.0, p[9], p[10]],
        ], dtype=np.float64)
        y = sosfilt(sos_d, up_w)
        return (y - ora_wn1.astype(np.float64)) * 1e4

    res_w = least_squares(resid_w, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=2000)
    pf_w = res_w.x
    print(f"  f64 wn fit SNR = {snr_db(ora_wn1.astype(np.float64) + res_w.fun * 1e-4, ora_wn1):7.2f} dB (init SNR = {snr_db(ora_wn1.astype(np.float64) + resid_w(p_init) * 1e-4, ora_wn1):7.2f} dB)")
    for nm, v0, vf in zip(names, p_init, pf_w):
        step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
        du_cont = (vf - f32(v0)) / step
        print(f"    {nm:6s}: ref={v0:+.10e} ({f32hex(v0)}) | fit={vf:+.10e} ({f32hex(vf)}) | delta_f32_ulp={du_cont:+7.2f}")


if __name__ == "__main__":
    main()
