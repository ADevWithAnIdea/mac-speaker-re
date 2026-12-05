import array
import ctypes
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    N = 4096
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_4 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl4 = run_t3(lib_bq, lp4, xm, 4)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    up1_no6 = array.array("f", [0.0] * N); up4_no6 = array.array("f", [0.0] * N); up5_no6 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])
        up1_no6[k] = yl1[k]; up4_no6[k] = yl4[k]; up5_no6[k] = yl5[k]

    s_imp = array.array("f", [0.0] * (128 * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    xm_i = array.array("f", [0.0] * 128); xm_i[0] = 1.0
    yl_i = run_t3(lib_bq, lp4, xm_i, 1)
    up_i = array.array("f", [0.0] * 128); up_i_no6 = array.array("f", [0.0] * 128)
    for k in range(0, 128, 6):
        up_i[k] = f32(6.0 * yl_i[k]); up_i_no6[k] = yl_i[k]

    # 1. Inspect m2_imp[0..35] vs Antoniou NAIVE-u all_on_s0 (3, 2, 1, 0)!
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    qi = run_t3(lib_bq, [s_all0[i] for i in (3, 2, 1, 0)], up_i, 1)
    print("=== 1. Sample-by-sample m2_imp vs NAIVE-u all_on_s0 (3,2,1,0) ===")
    for n in range(36):
        u = ulp_diff(qi[n], m2_imp[n])
        print(f"  n={n:2d}: ora={m2_imp[n]:+.8e} ({f32hex(m2_imp[n])}) pred={qi[n]:+.8e} ulp={u:+4d}")

    # 2. Test ALL 24 permutations x gain placement (on s0, s1, s2, s3, unity_DC, post_g, pre_g, fold6_on_s0..s3, fold6_post)!
    print("\n=== 2. Sweep ALL 24 perms x gain placements (including 6.0 placement!) ===")
    # Build base normalized sections (b0=1, b1=b1/b0, b2=1, a1, a2) and s0 (1, 1, 0, a1, 0)
    base = [(1.0, 1.0, 0.0, sd[0][3], 0.0)] + [(1.0, s[1] / s[0], 1.0, s[3], s[4]) for s in sd[1:]]
    best_rows = []
    for gmode in ["on_s0", "on_s1", "on_s2", "on_s3", "unity_DC", "on_s0_6in", "on_s3_6in", "unity_DC_6s0", "unity_DC_6s3", "post_g", "post_6g"]:
        secs = []
        fold6 = "6" in gmode
        post_mul = None
        if gmode == "unity_DC":
            secs = [tuple(f32(v) for v in s) for s in sd]
        elif gmode == "unity_DC_6s0":
            secs = [(f32(6.0 * sd[0][0]), f32(6.0 * sd[0][1]), f32(0.0), f32(sd[0][3]), f32(0.0))] + [tuple(f32(v) for v in s) for s in sd[1:]]
        elif gmode == "unity_DC_6s3":
            secs = [tuple(f32(v) for v in s) for s in sd[:3]] + [(f32(6.0 * sd[3][0]), f32(6.0 * sd[3][1]), f32(6.0 * sd[3][2]), f32(sd[3][3]), f32(sd[3][4]))]
        elif gmode.startswith("on_s"):
            idx_g = int(gmode[4])
            mul = 6.0 * g_tot if fold6 else g_tot
            for j in range(4):
                b0, b1, b2, a1, a2 = base[j]
                if j == idx_g:
                    secs.append((f32(mul * b0), f32(mul * b1), f32(mul * b2), f32(a1), f32(a2)))
                else:
                    secs.append((f32(b0), f32(b1), f32(b2), f32(a1), f32(a2)))
        elif gmode in ("post_g", "post_6g"):
            secs = [(f32(b0), f32(b1), f32(b2), f32(a1), f32(a2)) for (b0, b1, b2, a1, a2) in base]
            post_mul = f32(6.0 * g_tot) if fold6 else f32(g_tot)

        ui = up_i_no6 if fold6 else up_i
        u1 = up1_no6 if fold6 else up1
        u4 = up4_no6 if fold6 else up4
        u5 = up5_no6 if fold6 else up5

        for perm in itertools.permutations([0, 1, 2, 3]):
            cand = [secs[i] for i in perm]
            qi_ = run_t3(lib_bq, cand, ui, 1)
            q1_ = run_t3(lib_bq, cand, u1, 1)
            q5_ = run_t3(lib_bq, cand, u5, 512)
            if post_mul is not None:
                qi_ = array.array("f", [f32(v * post_mul) for v in qi_])
                q1_ = array.array("f", [f32(v * post_mul) for v in q1_])
                q5_ = array.array("f", [f32(v * post_mul) for v in q5_])
            si = oracle.compare_f32(m2_imp, qi_)["snr_db"]
            s1 = oracle.compare_f32(m2_1, q1_)["snr_db"]
            s5 = oracle.compare_f32(m2_5, q5_)["snr_db"]
            u1m = oracle.compare_f32(m2_1, q1_)["max_ulp"]
            u5m = oracle.compare_f32(m2_5, q5_)["max_ulp"]
            best_rows.append((s5, s1, si, u1m, u5m, gmode, perm))

    best_rows.sort(reverse=True)
    for row in best_rows[:20]:
        s5, s1, si, u1m, u5m, gmode, perm = row
        print(f"  {gmode:13s} perm={perm}: bs512={s5:6.2f} (u={u5m:6d}) | bs1={s1:6.2f} (u={u1m:6d}) | imp={si:6.2f} dB")

    # 3. Also test q_terms = 1, 2, 3, 4, 5, 6 and Antoniou's truncated series for sigma0, Omega_i, k!
    print("\n=== 3. Test Antoniou q_terms = 1..6 (on_s0, perm=(3,2,1,0)) ===")
    for qt in [1, 2, 3, 4, 5, 6]:
        _, sd_t = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=qt)
        gt = math.prod(s[0] for s in sd_t)
        sa = [(f32(gt), f32(gt), f32(0.0), f32(sd_t[0][3]), f32(0.0))] + [
            (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd_t[1:]
        ]
        cand = [sa[i] for i in (3, 2, 1, 0)]
        qi_ = run_t3(lib_bq, cand, up_i, 1)
        q1_ = run_t3(lib_bq, cand, up1, 1)
        q5_ = run_t3(lib_bq, cand, up5, 512)
        print(f"  q_terms={qt}: imp={oracle.compare_f32(m2_imp, qi_)['snr_db']:6.2f} (u0..5={[ulp_diff(qi_[k], m2_imp[k]) for k in range(6)]}) | bs1={oracle.compare_f32(m2_1, q1_)['snr_db']:6.2f} | bs512={oracle.compare_f32(m2_5, q5_)['snr_db']:6.2f} dB")


if __name__ == "__main__":
    main()
