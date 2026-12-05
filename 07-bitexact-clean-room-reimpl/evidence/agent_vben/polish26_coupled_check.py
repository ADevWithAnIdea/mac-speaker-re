import array
import ctypes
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


def step_ulp(x, delta):
    i = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
    if i < 0: i = -0x80000000 - i
    i += delta
    if i < 0: i = -0x80000000 - i
    return struct.unpack("<f", struct.pack("<i", i))[0]


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    cand0 = [s_all0[i] for i in (3, 2, 1, 0)]

    N_imp = 1024
    s_imp = array.array("f", [0.0] * (N_imp * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm_i = array.array("f", [0.0] * N_imp); xm_i[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2
    m2_i = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    yl_i = run_t3(lib_bq, lp4, xm_i, 1)
    up_i = array.array("f", [0.0] * N_imp)
    for k in range(0, N_imp, 6): up_i[k] = f32(6.0 * yl_i[k])

    qi = run_t3(lib_bq, cand0, up_i, 1)
    print("=== 1. Error growth across time windows on impulse (fc=230, p3=4, bs=1) ===")
    for a, b in [(0, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1024)]:
        st = oracle.compare_f32(m2_i[a:b], qi[a:b])
        print(f"  n=[{a:3d}:{b:4d}]: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}, max_ulp={st['max_ulp']}")

    # 2. Check COUPLED (da1, da2) grid on LR4_LP(230) FIRST!!
    print("\n=== 2. Check coupled (da1, da2, db0) on LR4_LP(230) (holding H_AI fixed at cand0) ===")
    N_wn = 2048
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N_wn * 2))
    xm_w = array.array("f", [0.0] * N_wn)
    for i in range(N_wn):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm_w[i] = v
    m2_w1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_w5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    b0, b1, b2, a1, a2 = lp4[0]
    print(f"  LR4_LP(230) base: b0={f32hex(b0)}, b1={f32hex(b1)}, b2={f32hex(b2)}, a1={f32hex(a1)}, a2={f32hex(a2)}")
    best_lp = (0.0, None)
    for da1 in range(-2, 3):
        for da2 in range(-2, 3):
            for db0 in range(-2, 3):
                nb0 = step_ulp(b0, db0); nb1 = f32(2.0 * nb0)
                na1 = step_ulp(a1, da1); na2 = step_ulp(a2, da2)
                lp_c = [(nb0, nb1, nb0, na1, na2)] * 2
                yl1 = run_t3(lib_bq, lp_c, xm_w, 1)
                up1 = array.array("f", [0.0] * N_wn)
                for k in range(0, N_wn, 6): up1[k] = f32(6.0 * yl1[k])
                q1 = run_t3(lib_bq, cand0, up1, 1)
                s1 = oracle.compare_f32(m2_w1, q1)["snr_db"]
                if s1 > best_lp[0]:
                    best_lp = (s1, (da1, da2, db0))
    print(f"  Best LR4_LP(230) tweak: snr_bs1={best_lp[0]:.2f} dB at (da1,da2,db0)={best_lp[1]}")

    # 3. NOW check COUPLED (da1, da2) and (da1, da2, db1) on EACH section of H_AI (s3, s2, s1, s0)!
    yl_w1 = run_t3(lib_bq, lp4, xm_w, 1)
    yl_w5 = run_t3(lib_bq, lp4, xm_w, 512)
    up_w1 = array.array("f", [0.0] * N_wn); up_w5 = array.array("f", [0.0] * N_wn)
    for k in range(0, N_wn, 6):
        up_w1[k] = f32(6.0 * yl_w1[k]); up_w5[k] = f32(6.0 * yl_w5[k])

    print("\n=== 3. Coupled (da1, da2) search on EACH section of H_AI (starting from cand0, all_on_s0) ===")
    cur = [list(s) for s in cand0]
    m2_i_np = np.array(m2_i, dtype=np.float64)
    m2_w1_np = np.array(m2_w1, dtype=np.float64)
    m2_w5_np = np.array(m2_w5, dtype=np.float64)

    def eval_c(secs):
        q1 = np.array(run_t3(lib_bq, secs, up_w1, 1), dtype=np.float64)
        q5 = np.array(run_t3(lib_bq, secs, up_w5, 512), dtype=np.float64)
        qi_ = np.array(run_t3(lib_bq, secs, up_i, 1), dtype=np.float64)
        s1 = 10 * np.log10(np.sum(m2_w1_np**2) / np.sum((m2_w1_np - q1)**2))
        s5 = 10 * np.log10(np.sum(m2_w5_np**2) / np.sum((m2_w5_np - q5)**2))
        si = 10 * np.log10(np.sum(m2_i_np**2) / np.sum((m2_i_np - qi_)**2))
        return s1, s5, si

    print(f"  Start: bs1={eval_c(cur)[0]:.2f}, bs512={eval_c(cur)[1]:.2f}, imp1024={eval_c(cur)[2]:.2f} dB")
    for rnd in range(4):
        any_imp = False
        for si in range(4):
            is_1st = (cur[si][2] == 0.0 and cur[si][4] == 0.0)
            best_score = sum(eval_c(cur))
            best_cand = None
            if is_1st:
                for da1 in range(-5, 6):
                    for db0 in range(-5, 6):
                        c = [list(s) for s in cur]
                        c[si][0] = step_ulp(cur[si][0], db0)
                        c[si][1] = step_ulp(cur[si][1], db0)
                        c[si][3] = step_ulp(cur[si][3], da1)
                        sc = sum(eval_c(c))
                        if sc > best_score + 1e-4:
                            best_score = sc; best_cand = (c, (db0, da1))
            else:
                # Try coupled (da1, da2) in [-6..6]^2 where |da1 + 2*da2| small (preserving DC!), plus db1 in [-2..2]
                for da1 in range(-6, 7):
                    for da2 in range(-6, 7):
                        if abs(da1 + da2) > 4:
                            continue
                        c = [list(s) for s in cur]
                        c[si][3] = step_ulp(cur[si][3], da1)
                        c[si][4] = step_ulp(cur[si][4], da2)
                        sc = sum(eval_c(c))
                        if sc > best_score + 1e-4:
                            best_score = sc; best_cand = (c, (da1, da2, 0))
                if best_cand is not None:
                    cur = best_cand[0]; any_imp = True
                    s1, s5, simp = eval_c(cur)
                    print(f"    rnd={rnd} sec[{si}] (da1,da2)={best_cand[1][:2]}: bs1={s1:.2f} bs512={s5:.2f} imp1024={simp:.2f}")
                # Now also try db1 in [-8..8]
                best_score = sum(eval_c(cur)); best_cand = None
                for db1 in range(-8, 9):
                    c = [list(s) for s in cur]
                    c[si][1] = step_ulp(cur[si][1], db1)
                    sc = sum(eval_c(c))
                    if sc > best_score + 1e-4:
                        best_score = sc; best_cand = (c, db1)
            if best_cand is not None:
                cur = best_cand[0]; any_imp = True
                s1, s5, simp = eval_c(cur)
                print(f"    rnd={rnd} sec[{si}] move={best_cand[1]}: bs1={s1:.2f} bs512={s5:.2f} imp1024={simp:.2f}")
        if not any_imp:
            break

    print("\n  Final delta ULPs vs Antoniou NAIVE-u:")
    for si in range(4):
        d = [ulp_diff(cur[si][k], cand0[si][k]) for k in range(5)]
        print(f"    sec[{si}]: delta={d} | hex={[f32hex(v) for v in cur[si]]}")


if __name__ == "__main__":
    main()
