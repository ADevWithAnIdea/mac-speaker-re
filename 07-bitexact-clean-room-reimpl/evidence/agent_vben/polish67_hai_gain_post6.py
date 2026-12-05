import array
import ctypes
import itertools
import math
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt, sosfreqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    rng = np.random.default_rng(777)
    N = 4096
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1_6 = array.array("f", [0.0]) * N; up1_1 = array.array("f", [0.0]) * N
    up5_6 = array.array("f", [0.0]) * N; up5_1 = array.array("f", [0.0]) * N
    for k in range(0, N, 6):
        up1_6[k] = f32(6.0 * yl1[k]); up1_1[k] = yl1[k]
        up5_6[k] = f32(6.0 * yl5[k]); up5_1[k] = yl5[k]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    base = [(1.0, 1.0, 0.0, sd[0][3], 0.0)] + [(1.0, s[1] / s[0], 1.0, s[3], s[4]) for s in sd[1:]]
    # Reference f64 with Antoniou f32 poles/zeros
    s_ref = [(f32(g_tot), f32(g_tot), 0.0, f32(sd[0][3]), 0.0)] + [
        (1.0, f32(s[1] / s[0]), 1.0, f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    y_f64 = sosfilt(np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in s_ref], dtype=np.float64), np.array(up1_6, dtype=np.float64))
    e_ora = m2_1 - y_f64

    # Build a rich library of textbook/MATLAB gain distributions!
    def build_candidates():
        cands = []
        # 1. Pre-g and post-g (with 6 pre vs 6 post vs 6*g pre vs 6*g post!)
        b_f32 = [(f32(b0), f32(b1), f32(b2), f32(a1), f32(a2)) for (b0, b1, b2, a1, a2) in base]
        cands.append(("base + pre6 + post_g", b_f32, 6.0, g_tot))
        cands.append(("base + pre1 + post_6g", b_f32, 1.0, 6.0 * g_tot))
        cands.append(("base + pre_6g + post1", b_f32, 6.0 * g_tot, 1.0))
        cands.append(("base + pre_g + post6", b_f32, g_tot, 6.0))

        # 2. all_on_s0, on_s1, on_s2, on_s3 with pre1 + post6!
        for idx_g in range(4):
            secs = []
            for j in range(4):
                b0, b1, b2, a1, a2 = base[j]
                m = g_tot if j == idx_g else 1.0
                secs.append((f32(m * b0), f32(m * b1), f32(m * b2), f32(a1), f32(a2)))
            cands.append((f"on_s{idx_g} + pre1 + post6", secs, 1.0, 6.0))

        # 3. unity_DC with pre1 + post6!
        u_dc = [tuple(f32(v) for v in s) for s in sd]
        cands.append(("unity_DC + pre1 + post6", u_dc, 1.0, 6.0))
        # eq_g with pre1 + post6!
        g4 = g_tot ** 0.25
        eq_g = [(f32(g4 * b0), f32(g4 * b1), f32(g4 * b2), f32(a1), f32(a2)) for (b0, b1, b2, a1, a2) in base]
        cands.append(("eq_g + pre1 + post6", eq_g, 1.0, 6.0))
        # eq_6g (6*g_tot)^(1/4) with pre1 + post1!
        g4_6 = (6.0 * g_tot) ** 0.25
        eq_6g = [(f32(g4_6 * b0), f32(g4_6 * b1), f32(g4_6 * b2), f32(a1), f32(a2)) for (b0, b1, b2, a1, a2) in base]
        cands.append(("eq_6g + pre1 + post1", eq_6g, 1.0, 1.0))

        # 4. Per-section Linf (each section max|H_k| = 1) and cumulative Linf (MATLAB zp2sos 'inf') and L2 ('two')!
        for perm_name, perm in [("3210", (3, 2, 1, 0)), ("2310", (2, 3, 1, 0)), ("0123", (0, 1, 2, 3)), ("1230", (1, 2, 3, 0))]:
            # Individual Linf scaling: scale each section j by 1 / max|H_j|, remainder on last section!
            for norm_mode in ("ind_inf", "cum_inf", "cum_l2"):
                secs_p = [base[i] for i in perm]
                gains = []
                cum_H = np.ones(4096, dtype=np.complex128)
                rem = g_tot
                for idx, s in enumerate(secs_p):
                    _, Hj = sosfreqz(np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]]]), worN=4096)
                    if idx < 3:
                        if norm_mode == "ind_inf":
                            gj = 1.0 / np.max(np.abs(Hj))
                        elif norm_mode == "cum_inf":
                            cum_H = cum_H * Hj
                            gj = 1.0 / np.max(np.abs(cum_H))
                            cum_H = cum_H * gj
                        else:
                            cum_H = cum_H * Hj
                            gj = 1.0 / np.sqrt(np.mean(np.abs(cum_H)**2))
                            cum_H = cum_H * gj
                        gains.append(gj)
                        rem /= gj
                    else:
                        gains.append(rem)
                # Map back to (0,1,2,3) order? No, test directly in perm order!
                secs_f = [(f32(g * s[0]), f32(g * s[1]), f32(g * s[2]), f32(s[3]), f32(s[4])) for g, s in zip(gains, secs_p)]
                for pre_m, post_m, tag in [(6.0, 1.0, "pre6"), (1.0, 6.0, "post6")]:
                    cands.append((f"{norm_mode}_{perm_name}_{tag}_FIXED", secs_f, pre_m, post_m))
        return cands

    rows = []
    for name, secs, pre_m, post_m in build_candidates():
        fixed = name.endswith("_FIXED")
        perms = [(0, 1, 2, 3)] if fixed else [(3, 2, 1, 0), (2, 3, 1, 0), (3, 1, 2, 0), (1, 2, 3, 0), (0, 1, 2, 3), (0, 3, 2, 1), (2, 1, 3, 0)]
        u1 = up1_6 if pre_m == 6.0 else (up1_1 if pre_m == 1.0 else array.array("f", [f32(pre_m * yl1[k]) if k % 6 == 0 else 0.0 for k in range(N)]))
        u5 = up5_6 if pre_m == 6.0 else (up5_1 if pre_m == 1.0 else array.array("f", [f32(pre_m * yl5[k]) if k % 6 == 0 else 0.0 for k in range(N)]))
        for perm in perms:
            cand = [secs[i] for i in perm]
            q1 = run_t3(lib_bq, cand, u1, 1)
            q5 = run_t3(lib_bq, cand, u5, 512)
            if post_m != 1.0:
                pm = f32(post_m)
                q1 = array.array("f", [f32(v * pm) for v in q1])
                q5 = array.array("f", [f32(v * pm) for v in q5])
            q1n = np.array(q1, dtype=np.float64); q5n = np.array(q5, dtype=np.float64)
            eq = q1n - y_f64
            c1 = np.dot(e_ora, eq) / (np.linalg.norm(e_ora) * np.linalg.norm(eq))
            s1 = 10 * np.log10(np.sum(m2_1**2) / np.sum((m2_1 - q1n)**2))
            s5 = 10 * np.log10(np.sum(m2_5**2) / np.sum((m2_5 - q5n)**2))
            rows.append((c1, s1, s5, name, perm))

    rows.sort(reverse=True)
    print("=== Top 18 candidates by bs=1 rounding-noise correlation corr(e_ora, e_q) ===")
    for c1, s1, s5, nm, perm in rows[:18]:
        print(f"  {nm:28s} {perm}: corr1={c1:+.5f} | bs1={s1:6.2f} dB | bs512={s5:6.2f} dB")

    rows.sort(key=lambda r: r[2], reverse=True)
    print("\n=== Top 12 candidates by bs=512 SNR ===")
    for c1, s1, s5, nm, perm in rows[:12]:
        print(f"  {nm:28s} {perm}: corr1={c1:+.5f} | bs1={s1:6.2f} dB | bs512={s5:6.2f} dB")


if __name__ == "__main__":
    main()
