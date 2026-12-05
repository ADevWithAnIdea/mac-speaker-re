import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff


def run_m2(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        inter[2 * i] = x_mono[i]
        inter[2 * i + 1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return oracle.deinterleave(out, 2)[0]


def design_antoniou_blt_f32(n=7, rp=1.0, rs=100.0, fp=2000.0, fs=48000.0, mode="f64_analog_f32_blt"):
    """Test bilinear transform precision variants on Antoniou's 7th-order Elliptic analog prototype."""
    ep = math.sqrt(10.0 ** (rp / 10.0) - 1.0)
    es = math.sqrt(10.0 ** (rs / 10.0) - 1.0)
    k1 = ep / es
    k1p = math.sqrt(1.0 - k1 * k1)
    u1 = (1.0 - math.sqrt(k1p)) / (2.0 * (1.0 + math.sqrt(k1p)))
    q1 = u1 + 2.0 * (u1 ** 5) + 15.0 * (u1 ** 9) + 150.0 * (u1 ** 13)
    q = q1 ** (1.0 / n)

    num_k = sum(q ** (m * (m + 1)) for m in range(8))
    den_k = 1.0 + 2.0 * sum(q ** (m * m) for m in range(1, 9))
    k = 4.0 * math.sqrt(q) * ((num_k / den_k) ** 2)

    # Analog prototype poles/zeros normalized to wp = 1 (or wp = wa)
    # Using Antoniou Eq. 11.49-11.61:
    # First compute Lambda = 1/(2n) ln((10^(rp/20)+1)/(10^(rp/20)-1))
    g_rp = 10.0 ** (rp / 20.0)
    lam = math.log((g_rp + 1.0) / (g_rp - 1.0)) / (2.0 * n)
    # sigma0:
    num_s0 = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * lam) for m in range(8))
    den_s0 = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * lam) for m in range(1, 9))
    s0_proto = abs(2.0 * (q ** 0.25) * num_s0 / den_s0)

    # W:
    W = math.sqrt((1.0 + k * s0_proto * s0_proto) * (1.0 + s0_proto * s0_proto / k))

    # Prewarp:
    wa = math.tan(math.pi * fp / fs)
    wa_f = f32(wa)

    # Scale by sqrt(k) to normalize passband edge to 1, then scale by wa (or 2*fs*wa)
    sk = math.sqrt(k)
    p0 = s0_proto / sk  # real pole magnitude at wp=1

    # Complex poles & zeros for i = 1..3
    sections_analog = []
    for i in range(1, (n - 1) // 2 + 1):
        mu = i
        num_o = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * math.pi * mu / n) for m in range(8))
        den_o = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * math.pi * mu / n) for m in range(1, 9))
        om_i = 2.0 * (q ** 0.25) * num_o / den_o
        V_i = math.sqrt((1.0 - k * om_i * om_i) * (1.0 - om_i * om_i / k))
        den_p = 1.0 + (s0_proto * om_i) ** 2
        sr_i = (s0_proto * V_i) / den_p / sk  # positive magnitude of real part
        si_i = (om_i * W) / den_p / sk
        wz_i = (1.0 / om_i) / sk
        sections_analog.append((sr_i, si_i, wz_i))

    # Bilinear transform variants
    sos = []
    if mode == "f64_analog_f32_blt":
        # 1st order: H(s) = p0 / (s/wa + p0) -> s = (1 - z^-1)/(1 + z^-1)
        # p0*wa / (1 + p0*wa) * (1 + z^-1) / (1 + (p0*wa - 1)/(p0*wa + 1) z^-1)
        p0w = f32(f32(p0) * wa_f)
        a1_0 = f32(f32(p0w - 1.0) / f32(p0w + 1.0))
        b0_0 = f32(p0w / f32(p0w + 1.0))
        sos.append((b0_0, b0_0, 0.0, a1_0, 0.0))
        for sr_i, si_i, wz_i in sections_analog:
            # H(s) = ((s/wa)^2 + wz^2) / ((s/wa)^2 + 2*sr*(s/wa) + (sr^2 + si^2)) * (sr^2+si^2)/wz^2
            srw = f32(f32(sr_i) * wa_f)
            siw = f32(f32(si_i) * wa_f)
            wzw = f32(f32(wz_i) * wa_f)
            c0 = f32(f32(srw * srw) + f32(siw * siw))
            c1 = f32(2.0 * srw)
            w2 = f32(wzw * wzw)
            den = f32(f32(1.0 + c1) + c0)
            a1 = f32(f32(2.0 * f32(c0 - 1.0)) / den)
            a2 = f32(f32(f32(1.0 - c1) + c0) / den)
            # unit-b0 numerator: 1 + b1 z^-1 + z^-2
            b1 = f32(f32(2.0 * f32(w2 - 1.0)) / f32(w2 + 1.0))
            g = f32(f32(c0 / w2) * f32(f32(w2 + 1.0) / den))
            sos.append((g, f32(g * b1), g, a1, a2))
    elif mode == "f64_analog_f32_blt_2fs":
        # T = 1/fs, 2/T = 2*fs = 96000.0
        c2fs = f32(2.0 * fs)
        wp = f32(c2fs * wa_f)
        p0w = f32(f32(p0) * wp)
        den0 = f32(c2fs + p0w)
        a1_0 = f32(f32(p0w - c2fs) / den0)
        b0_0 = f32(p0w / den0)
        sos.append((b0_0, b0_0, 0.0, a1_0, 0.0))
        for sr_i, si_i, wz_i in sections_analog:
            srw = f32(f32(sr_i) * wp)
            siw = f32(f32(si_i) * wp)
            wzw = f32(f32(wz_i) * wp)
            c0 = f32(f32(srw * srw) + f32(siw * siw))
            c1 = f32(f32(2.0 * srw) * c2fs)
            c2 = f32(c2fs * c2fs)
            w2 = f32(wzw * wzw)
            den = f32(f32(c2 + c1) + c0)
            a1 = f32(f32(2.0 * f32(c0 - c2)) / den)
            a2 = f32(f32(f32(c2 - c1) + c0) / den)
            b1 = f32(f32(2.0 * f32(w2 - c2)) / f32(w2 + c2))
            g = f32(f32(c0 / w2) * f32(f32(w2 + c2) / den))
            sos.append((g, f32(g * b1), g, a1, a2))
    elif mode == "f64_blt_2fs":
        c2fs = 2.0 * fs
        wp = c2fs * wa
        p0w = p0 * wp
        den0 = c2fs + p0w
        a1_0 = f32((p0w - c2fs) / den0)
        b0_0 = f32(p0w / den0)
        sos.append((b0_0, b0_0, 0.0, a1_0, 0.0))
        for sr_i, si_i, wz_i in sections_analog:
            srw = sr_i * wp
            siw = si_i * wp
            wzw = wz_i * wp
            c0 = srw * srw + siw * siw
            c1 = 2.0 * srw * c2fs
            c2 = c2fs * c2fs
            w2 = wzw * wzw
            den = c2 + c1 + c0
            a1 = f32(2.0 * (c0 - c2) / den)
            a2 = f32((c2 - c1 + c0) / den)
            b1 = f32(2.0 * (w2 - c2) / (w2 + c2))
            g = f32((c0 / w2) * ((w2 + c2) / den))
            sos.append((g, f32(g * b1), g, a1, a2))
    elif mode == "f32_s_to_z":
        # z = (1 + s*wa)/(1 - s*wa) in float32 directly!
        p0w = f32(f32(p0) * wa_f)
        z_p0 = f32(f32(1.0 - p0w) / f32(1.0 + p0w))
        a1_0 = f32(-z_p0)
        b0_0 = f32(f32(1.0 + a1_0) * 0.5)
        sos.append((b0_0, b0_0, 0.0, a1_0, 0.0))
        for sr_i, si_i, wz_i in sections_analog:
            # s_p = (-sr + j*si) * wa
            srw = f32(f32(sr_i) * wa_f)
            siw = f32(f32(si_i) * wa_f)
            wzw = f32(f32(wz_i) * wa_f)
            # z_p = ((1 - srw) + j*siw) / ((1 + srw) - j*siw)
            re_n = f32(1.0 - srw)
            re_d = f32(1.0 + srw)
            denom = f32(f32(re_d * re_d) + f32(siw * siw))
            zp_re = f32(f32(f32(re_n * re_d) - f32(siw * siw)) / denom)
            zp_im = f32(f32(f32(siw * re_d) + f32(re_n * siw)) / denom)
            a1 = f32(-2.0 * zp_re)
            a2 = f32(f32(zp_re * zp_re) + f32(zp_im * zp_im))
            # z_z = (1 + j*wzw)/(1 - j*wzw) -> re = (1 - wzw^2)/(1 + wzw^2)
            w2 = f32(wzw * wzw)
            zz_re = f32(f32(1.0 - w2) / f32(1.0 + w2))
            b1 = f32(-2.0 * zz_re)
            g = f32(f32(f32(1.0 + a1) + a2) / f32(2.0 + b1))
            sos.append((g, f32(g * b1), g, a1, a2))
    return sos


def main():
    # 1. Verify LR_LP b0_lp directly from oracle by comparing p3=2, 4, 6, 8 at x[0]=1.0!
    print("=== 1. Direct check of LR_LP b0_lp via p3=2, 4, 6, 8 at x[0]=1.0 (bs=1) ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        m0s = {}
        for p3 in [2, 4, 6, 8]:
            x = [0.0] * 16; x[0] = 1.0
            m0s[p3] = run_m2(x, fc=fc, p3=p3, bs=1)[0]
        # Compare m0(p3=4)/m0(p3=2) vs our Butt(2) b0_lp!
        lp2 = butt_lp_exact(fc, 2)
        b0_our = lp2[0][0]
        r42 = m0s[4] / m0s[2]
        # Also compute m0 / (6 * prod(b0_lp)) for each p3!
        print(f"  fc={fc:8.3f}: b0_our={b0_our:.10e} ({f32hex(b0_our)}), m0(4)/m0(2)={r42:.10e} (ulp_vs_b0={ulp_diff(f32(r42), b0_our)})")
        for p3 in [2, 4, 6, 8]:
            lp = butt_lp_exact(fc, p3 // 2) * 2
            yl0 = 1.0
            for sec in lp:
                yl0 = f32(yl0 * sec[0])
            g_est = m0s[p3] / (6.0 * yl0)
            print(f"    p3={p3}: yl0={yl0:.10e} ({f32hex(yl0)}), m0={m0s[p3]:.10e} ({f32hex(m0s[p3])}), m0/(6*yl0)={g_est:.10e} ({f32hex(g_est)})")

    # 2. Check p3=2 (1st-order LR2 = 2x 1st-order Butt1 LP) on 20 random mantissas!
    # Wait: p3=2 has ord_half=1 -> 2x Butt1 LP! Let's check what p3=2 gives!
    print("\n=== 2. Check m2[0] on 20 exact power-of-2-scaled & random mantissas at fc=230, p3=2 vs p3=4 ===")
    # Actually at x[0]=1.0, sweep 20 frequencies fc to vary yl0!
    fcs = np.linspace(50.0, 250.0, 20)
    obs_p34 = []
    for fc in fcs:
        fc_f = float(f32(fc))
        x = [0.0] * 16; x[0] = 1.0
        m = run_m2(x, fc=fc_f, p3=4, bs=1)
        lp = butt_lp_exact(fc_f, 2) * 2
        yl0 = f32(lp[0][0] * lp[0][0])
        up0 = f32(6.0 * yl0)
        obs_p34.append((fc_f, yl0, up0, m[0]))
    for name, fn in [
        ("pre6 g=0x37ace4e5", lambda yl0, up0: f32(up0 * struct.unpack("<f", struct.pack("<I", 0x37ace4e5))[0])),
        ("pre6 g=0x37ace4e6", lambda yl0, up0: f32(up0 * struct.unpack("<f", struct.pack("<I", 0x37ace4e6))[0])),
        ("fold6 g=0x3901abac", lambda yl0, up0: f32(yl0 * struct.unpack("<f", struct.pack("<I", 0x3901abac))[0])),
        ("fold6 g=0x3901abad", lambda yl0, up0: f32(yl0 * struct.unpack("<f", struct.pack("<I", 0x3901abad))[0])),
    ]:
        ulps = [ulp_diff(fn(yl0, up0), m0) for (_, yl0, up0, m0) in obs_p34]
        print(f"  {name:20s}: max|ulp|={max(abs(u) for u in ulps)}, zero={ulps.count(0):2d}/20, ulps={ulps}")

    # 3. Compare Antoniou BLT variants' poles/zeros against our reference Antoniou f64 & polish26 target!
    print("\n=== 3. Compare Antoniou BLT variants vs f64 reference (and polish26 target deltas!) ===")
    _, sd_ref = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    print("  Reference f64 Antoniou (s0, s1, s2, s3):")
    for idx, s in enumerate(sd_ref):
        b0, b1, b2, a1, a2 = [f32(v) for v in s]
        b1n = f32(s[1] / s[0])
        print(f"    s{idx}: b0={f32hex(b0)} b1n={f32hex(b1n)} a1={f32hex(a1)} a2={f32hex(a2)}")

    for mode in ["f64_analog_f32_blt", "f64_analog_f32_blt_2fs", "f64_blt_2fs", "f32_s_to_z"]:
        sos = design_antoniou_blt_f32(mode=mode)
        print(f"  Mode: {mode}")
        for idx, (s, sr) in enumerate(zip(sos, sd_ref)):
            b1n = f32(s[1] / s[0]) if s[0] != 0 else 0.0
            b1n_r = f32(sr[1] / sr[0])
            print(
                f"    s{idx}: d_b1n={ulp_diff(b1n, b1n_r):+4d}, "
                f"d_a1={ulp_diff(s[3], f32(sr[3])):+4d}, "
                f"d_a2={ulp_diff(s[4], f32(sr[4])):+4d}"
            )

    # 4. Also check scipy.signal.ellip + bilinear in f32!
    z_a, p_a, k_a = signal.ellipap(7, 1.0, 100.0)
    wa = math.tan(math.pi * 2000.0 / 48000.0)
    z_d, p_d, k_d = signal.bilinear_zpk(z_a * wa * 2.0 * 48000.0, p_a * wa * 2.0 * 48000.0, k_a * (wa * 2.0 * 48000.0) ** (len(p_a) - len(z_a)), 48000.0)
    sos_sp = signal.zpk2sos(z_d, p_d, k_d)
    print("  Mode: scipy ellipap -> bilinear_zpk:")
    # Match sections by a2 ascending
    sos_sp_sorted = sorted(sos_sp, key=lambda r: r[5])
    for idx, (s, sr) in enumerate(zip(sos_sp_sorted, sd_ref)):
        b1n = f32(s[1] / s[0])
        b1n_r = f32(sr[1] / sr[0])
        print(
            f"    s{idx}: d_b1n={ulp_diff(b1n, b1n_r):+4d}, "
            f"d_a1={ulp_diff(f32(s[4]), f32(sr[3])):+4d}, "
            f"d_a2={ulp_diff(f32(s[5]), f32(sr[4])):+4d}"
        )


if __name__ == "__main__":
    main()
