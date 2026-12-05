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


def main():
    # 1. Check ALL double/float variations of Antoniou's formula: how many ULPs do they change ANY coeff?
    rp = 1.0; rs = 100.0; fp = 2000.0; fs = 48000.0; N = 7
    ep_d = math.sqrt(10.0 ** (rp / 10.0) - 1.0)
    es_d = math.sqrt(10.0 ** (rs / 10.0) - 1.0)
    k1_d = ep_d / es_d

    # Compare u1 variants in IEEE-754 double!
    k1p_a = math.sqrt(1.0 - k1_d * k1_d)
    k1p_b = math.sqrt((1.0 - k1_d) * (1.0 + k1_d))
    # What if es = 10^(Rs/20) = 1e5 (ignoring the -1 in sqrt(10^10 - 1))?
    k1_no1 = ep_d / (10.0 ** (rs / 20.0))
    k1p_no1 = math.sqrt(1.0 - k1_no1 * k1_no1)
    # What if ep, es computed in float32, then u1 in double?
    ep_f = float(f32(math.sqrt(f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(0.1))) - 1.0)))
    es_f = float(f32(math.sqrt(f32(libm.powf(ctypes.c_float(10.0), ctypes.c_float(10.0))) - 1.0)))
    k1_f = ep_f / es_f
    k1p_f = math.sqrt(1.0 - k1_f * k1_f)
    # What if Antoniou uses D = (10^(Rs/10) - 1) / (10^(Rp/10) - 1) -> k = 1 / sqrt(D) -> k1 = sqrt(1/D)?
    D_ant = (10.0 ** (rs / 10.0) - 1.0) / (10.0 ** (rp / 10.0) - 1.0)
    k1_ant = 1.0 / math.sqrt(D_ant)
    k1p_ant = math.sqrt(1.0 - k1_ant * k1_ant)
    # What if k1p = (1 - k1^2)^0.5 -> sk1p = (1 - k1^2)^0.25 (pow vs sqrt(sqrt))?
    u_variants = [
        ("sqrt(1-k1^2), sqrt(k1p)", (1.0 - math.sqrt(k1p_a)) / (2.0 * (1.0 + math.sqrt(k1p_a)))),
        ("sqrt((1-k1)(1+k1)), sqrt", (1.0 - math.sqrt(k1p_b)) / (2.0 * (1.0 + math.sqrt(k1p_b)))),
        ("pow(1-k1^2, 0.25)", (1.0 - (1.0 - k1_d * k1_d) ** 0.25) / (2.0 * (1.0 + (1.0 - k1_d * k1_d) ** 0.25))),
        ("k1=ep/1e5 (no -1)", (1.0 - math.sqrt(k1p_no1)) / (2.0 * (1.0 + math.sqrt(k1p_no1)))),
        ("k1=1/sqrt(D_ant)", (1.0 - math.sqrt(k1p_ant)) / (2.0 * (1.0 + math.sqrt(k1p_ant)))),
        ("ep_f/es_f -> f64 u1", (1.0 - math.sqrt(k1p_f)) / (2.0 * (1.0 + math.sqrt(k1p_f)))),
        ("exact (no cancel)", (k1_d * k1_d) / (2.0 * (1.0 + k1p_a) * (1.0 + math.sqrt(k1p_a)) ** 2)),
    ]

    def build_from_u1(u1, wa, blt_f32=False):
        q1 = u1 + 2.0 * u1**5 + 15.0 * u1**9 + 150.0 * u1**13
        q = q1 ** (1.0 / 7.0)
        num_k = 1.0 + sum(q ** (m * (m + 1)) for m in range(1, 9))
        den_k = 1.0 + sum(2.0 * (q ** (m * m)) for m in range(1, 9))
        k = 4.0 * math.sqrt(q) * ((num_k / den_k) ** 2)
        sk = math.sqrt(k)
        D = 10.0 ** (rp / 20.0)
        lam = math.log((D + 1.0) / (D - 1.0)) / 14.0
        s_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sinh((2 * m + 1) * lam) for m in range(8))
        s_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cosh(2 * m * lam) for m in range(1, 9))
        sigma0 = abs(2.0 * (q ** 0.25) * s_num / s_den)
        W = math.sqrt((1.0 + k * sigma0 * sigma0) * (1.0 + sigma0 * sigma0 / k))

        p0 = sigma0 / sk
        if not blt_f32:
            w2 = wa * wa
            wp0 = wa * p0; d0 = 1.0 + wp0
            b0_0 = wp0 / d0; a1_0 = (wp0 - 1.0) / d0
            g_tot = b0_0
            secs = []
            for i in range(1, 4):
                ang = i * math.pi / 7.0
                o_num = sum(((-1) ** m) * (q ** (m * (m + 1))) * math.sin((2 * m + 1) * ang) for m in range(8))
                o_den = 1.0 + 2.0 * sum(((-1) ** m) * (q ** (m * m)) * math.cos(2 * m * ang) for m in range(1, 9))
                om_i = 2.0 * (q ** 0.25) * o_num / o_den
                V_i = math.sqrt((1.0 - k * om_i * om_i) * (1.0 - om_i * om_i / k))
                denom = 1.0 + (sigma0 * om_i) ** 2
                pr = (-sigma0 * V_i / denom) / sk
                pi_ = (om_i * W / denom) / sk
                wz = (1.0 / om_i) / sk
                c1 = -2.0 * pr; c0 = pr * pr + pi_ * pi_; wz2 = wz * wz
                g_dc = c0 / wz2
                wwz2 = w2 * wz2; wc1 = wa * c1; wc0 = w2 * c0
                den0 = 1.0 + wc1 + wc0
                b0j = g_dc * (1.0 + wwz2) / den0
                b1j = g_dc * 2.0 * (wwz2 - 1.0) / den0
                a1j = 2.0 * (wc0 - 1.0) / den0
                a2j = (1.0 - wc1 + wc0) / den0
                g_tot *= b0j
                secs.append((1.0, f32(b1j / b0j), 1.0, f32(a1j), f32(a2j)))
            secs = [secs[2], secs[1], secs[0], (f32(g_tot), f32(g_tot), 0.0, f32(a1_0), 0.0)]
            return g_tot, secs

    # Load impulse targets across 3 fc values at p3=4, bs=1!
    N_imp = 128
    s_imp = array.array("f", [0.0] * (N_imp * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm_i = array.array("f", [0.0] * N_imp); xm_i[0] = 1.0
    imps = {}
    for fc in [60.0, 119.65323638916016, 230.0]:
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        lp4 = butt_lp_exact(fc, 2) * 2
        yl = run_t3(lib_bq, lp4, xm_i, 1)
        up = array.array("f", [0.0]) * N_imp
        for k in range(0, N_imp, 6): up[k] = f32(6.0 * yl[k])
        imps[fc] = (m2, up)

    wa_d = math.tan(math.pi * fp / fs)
    wa_f = float(libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(fp / fs)))))
    print("=== Compare Antoniou u1 variants (wa_d vs wa_f) on impulse h[0..5] across 3 fc! ===")
    for nm, u1 in u_variants:
        for wnm, wa in [("wa_d", wa_d), ("wa_f", wa_f)]:
            if wnm == "wa_f" and nm not in ("sqrt(1-k1^2), sqrt(k1p)", "k1=1/sqrt(D_ant)", "exact (no cancel)"):
                continue
            gt, secs = build_from_u1(u1, wa)
            u_str = []
            for fc, (m2, up) in imps.items():
                q = run_t3(lib_bq, secs, up, 1)
                ulps = [ulp_diff(q[n], m2[n]) for n in range(6)]
                snr = oracle.compare_f32(m2, q)["snr_db"]
                u_str.append(f"fc{int(fc)}:{snr:6.2f}({ulps})")
            print(f"  {nm:26s} {wnm} g={f32hex(gt)} | " + " | ".join(u_str))

    # 2. WAIT A SECOND! Check if the 1-ULP difference between fc=60 (ulp=[0,0,0,0,0,0]) and fc=119.65 (ulp=[1,2,3,3,3,3])
    #    on m2_imp[0..5] is actually from `g_tot = 0x37ace4e5` vs `0x37ace4e6`!
    print("\n=== Check g_tot = 0x37ace4e5 (-1 ULP) vs 0x37ace4e6 on all 3 fc impulses (n=0..5)! ===")
    _, secs0 = build_from_u1(u_variants[0][1], wa_d)
    for dg in [-2, -1, 0, 1]:
        g_i = struct.unpack("<I", struct.pack("<f", f32(secs0[3][0])))[0] + dg
        gv = struct.unpack("<f", struct.pack("<I", g_i))[0]
        sc = secs0[:3] + [(gv, gv, 0.0, secs0[3][3], 0.0)]
        u_str = []
        for fc, (m2, up) in imps.items():
            q = run_t3(lib_bq, sc, up, 1)
            ulps = [ulp_diff(q[n], m2[n]) for n in range(6)]
            snr = oracle.compare_f32(m2, q)["snr_db"]
            u_str.append(f"fc{int(fc)}:{snr:6.2f}({ulps})")
        print(f"  dg={dg:+d} (g={f32hex(gv)}): " + " | ".join(u_str))


if __name__ == "__main__":
    main()
