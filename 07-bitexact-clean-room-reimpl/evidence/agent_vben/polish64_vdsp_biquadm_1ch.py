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
_f64p = ctypes.POINTER(ctypes.c_double)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib_bq.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def run_bqm1(secs_f64, x, bs):
    flat = array.array("d")
    for s in secs_f64:
        flat.extend(float(v) for v in s)
    n = len(x)
    out = array.array("f", [0.0]) * n
    lib_bq.run_biquadm_1ch(
        (ctypes.c_double * len(flat)).from_buffer(flat), len(secs_f64),
        (ctypes.c_float * n).from_buffer(x),
        (ctypes.c_float * n).from_buffer(out),
        n, bs,
    )
    return out


def butt_lp_f64(fc, order, sr=48000.0):
    w0 = 2.0 * math.pi * fc / sr
    sn = math.sin(w0); cs = math.cos(w0)
    sos = []
    for j in range(order // 2):
        ang = (2 * j + 1) * math.pi / (2 * order)
        alpha = 0.5 * sn * (2.0 * math.sin(ang))
        a2 = (1.0 - alpha) / (1.0 + alpha)
        a1 = -cs * (1.0 + a2)
        b0 = (1.0 + a1 + a2) * 0.25
        sos.append((b0, 2.0 * b0, b0, a1, a2))
    return sos


def main():
    # 1. First check: does vDSP_biquadm (C=1) on (double)(f32 coeffs) DIFFER AT ALL from run_t3?
    rng = np.random.default_rng(777)
    N = 4096
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    lp4_f32 = butt_lp_exact(230.0, 2) * 2
    lp4_f64 = butt_lp_f64(230.0, 2) * 2
    print("=== 1. Compare vDSP_biquadm(C=1) vs run_t3 on LR4_LP(230) ===")
    for bs in [1, 4, 8, 512]:
        y_t3 = run_t3(lib_bq, lp4_f32, xm, bs)
        y_bqm_f32 = run_bqm1(lp4_f32, xm, bs)
        y_bqm_f64 = run_bqm1(lp4_f64, xm, bs)
        st1 = oracle.compare_f32(y_t3, y_bqm_f32)
        st2 = oracle.compare_f32(y_t3, y_bqm_f64)
        print(f"  bs={bs:3d}: t3 vs bqm(f32_c): diffs={st1['diffs']:4d}/{N} max_ulp={st1['max_ulp']:3d} | t3 vs bqm(f64_c): diffs={st2['diffs']:4d}/{N} snr={st2['snr_db']:6.2f} dB")

    # 2. Test Monitor=2 (fc=230, p3=4, white noise AND impulse, bs=1, 4, 512) with:
    #    (a) LR4_LP = t3 vs bqm(f32_c) vs bqm(f64_c)
    #    (b) H_AI   = t3 vs bqm(f32_c) vs bqm(f64_c) x Antoniou(EXACT-u vs NAIVE-u) x (all_on_s0, unity_DC, eq_g) x key perms!
    print("\n=== 2. Monitor=2 (fc=230, p3=4, white noise N=4096) with vDSP_biquadm(C=1) vs t3! ===")
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_4 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    _, sd_nv = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    _, sd_ex = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=False, q_terms=8)

    def make_secs(sd, gmode, perm, quant_f32):
        g_tot = math.prod(s[0] for s in sd)
        if gmode == "all_on_s0":
            raw = [(g_tot, g_tot, 0.0, sd[0][3], 0.0)] + [(1.0, s[1] / s[0], 1.0, s[3], s[4]) for s in sd[1:]]
        elif gmode == "unity_DC":
            raw = list(sd)
        elif gmode == "eq_g":
            g4 = g_tot ** 0.25
            raw = [(g4, g4, 0.0, sd[0][3], 0.0)] + [(g4, g4 * s[1] / s[0], g4, s[3], s[4]) for s in sd[1:]]
        secs = [raw[i] for i in perm]
        if quant_f32:
            secs = [tuple(f32(v) for v in s) for s in secs]
        return secs

    for lp_nm, lp_fn in [
        ("LP=bqm(f32)", lambda x, bs: run_bqm1(lp4_f32, x, bs)),
        ("LP=bqm(f64)", lambda x, bs: run_bqm1(lp4_f64, x, bs)),
    ]:
        yl1 = lp_fn(xm, 1); yl4 = lp_fn(xm, 4); yl5 = lp_fn(xm, 512)
        up1 = array.array("f", [0.0]) * N; up4 = array.array("f", [0.0]) * N; up5 = array.array("f", [0.0]) * N
        for k in range(0, N, 6):
            up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

        for tag, sd in [("NAIVE-u", sd_nv), ("EXACT-u", sd_ex)]:
            for qf in [False, True]:
                for gm in ["all_on_s0", "unity_DC", "eq_g"]:
                    for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (0, 3, 2, 1), (1, 2, 3, 0)]:
                        secs = make_secs(sd, gm, perm, qf)
                        q1 = run_bqm1(secs, up1, 1)
                        q4 = run_bqm1(secs, up4, 4)
                        q5 = run_bqm1(secs, up5, 512)
                        st1 = oracle.compare_f32(m2_1, q1)
                        st4 = oracle.compare_f32(m2_4, q4)
                        st5 = oracle.compare_f32(m2_5, q5)
                        if st5["snr_db"] > 120.0 or st1["snr_db"] > 122.0:
                            print(
                                f"  {lp_nm} {tag} qf={int(qf)} {gm:9s} {perm}: "
                                f"bs1={st1['snr_db']:6.2f} (d={st1['diffs']:4d}, u={st1['max_ulp']:5d}) | "
                                f"bs4={st4['snr_db']:6.2f} | "
                                f"bs512={st5['snr_db']:6.2f} (d={st5['diffs']:4d}, u={st5['max_ulp']:5d})"
                            )

    # 3. ALSO test system_sounds Mon=2 (stock p3=8, fc=119.65, 96k fr, bs=512 AND bs=1) with vDSP_biquadm(C=1)!
    print("\n=== 3. system_sounds Mon=2 (96k fr, bs=512) with vDSP_biquadm(C=1) ===")
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    m2_sys5 = oracle.deinterleave(oracle.run_box("VirtBass", x_sys, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    inL, inR = oracle.deinterleave(x_sys, 2)
    Ns = len(inL)
    xms = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(Ns)])
    fc = 119.65323638916016
    lp8_f32 = butt_lp_exact(fc, 4) * 2
    lp8_f64 = butt_lp_f64(fc, 4) * 2
    for lp_nm, lp_c in [("LP=f32_c", lp8_f32), ("LP=f64_c", lp8_f64)]:
        yl = run_bqm1(lp_c, xms, 512)
        up = array.array("f", [0.0]) * Ns
        for k in range(0, Ns, 6): up[k] = f32(6.0 * yl[k])
        for tag, sd in [("NAIVE-u", sd_nv), ("EXACT-u", sd_ex)]:
            for qf in [False, True]:
                for gm in ["all_on_s0", "unity_DC", "eq_g"]:
                    for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (1, 2, 3, 0)]:
                        secs = make_secs(sd, gm, perm, qf)
                        q = run_bqm1(secs, up, 512)
                        st = oracle.compare_f32(m2_sys5, q)
                        if st["snr_db"] > 118.0:
                            print(f"  {lp_nm} {tag} qf={int(qf)} {gm:9s} {perm}: snr={st['snr_db']:6.2f} dB, diffs={st['diffs']}/{Ns}, max_abs={st['max_abs']:.3e}")


if __name__ == "__main__":
    main()
