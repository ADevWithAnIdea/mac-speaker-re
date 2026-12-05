import array
import ctypes
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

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
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)

    # Check Antoniou NAIVE-u vs EXACT-u vs stage02_virtbass on system_sounds (Mon=2, 96000 fr, bs=512 AND bs=1)!
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    m2_sys5 = oracle.deinterleave(oracle.run_box("VirtBass", x_sys, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    inL, inR = oracle.deinterleave(x_sys, 2)
    N = len(inL)
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    fc = 119.65323638916016
    lp8 = butt_lp_exact(fc, 4) * 2
    yl5 = run_t3(lib_bq, lp8, xm, 512)
    up5 = array.array("f", [0.0] * N)
    up5_no6 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up5[k] = f32(6.0 * yl5[k])
        up5_no6[k] = yl5[k]

    # Also test exact f64 reference of NAIVE-u on system_sounds!
    sos_nv_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)
    q_f64_sys = array.array("f", [f32(v) for v in sosfilt(sos_nv_f64, np.array(up5, dtype=np.float64))])
    st_f64 = oracle.compare_f32(m2_sys5, q_f64_sys)
    print(f"=== 1. system_sounds Mon=2 (96k fr, bs=512) ===")
    print(f"  NAIVE-u exact f64: snr={st_f64['snr_db']:.2f} dB, max_abs={st_f64['max_abs']:.3e}")

    # Test our old stage02_virtbass.py ellip vs EXACT-u vs NAIVE-u across scalings & perms!
    from stages.stage02_virtbass import design_elliptic_ai_f32
    old_ell = design_elliptic_ai_f32()
    q_old = run_t3(lib_bq, old_ell, up5, 512)
    st_old = oracle.compare_f32(m2_sys5, q_old)
    print(f"  OLD stage02 ellip: snr={st_old['snr_db']:.2f} dB, max_abs={st_old['max_abs']:.3e}")

    _, sd_ex = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=False, q_terms=8)
    for tag, sd_ in [("EXACT-u", sd_ex), ("NAIVE-u", sd)]:
        gt = math.prod(s[0] for s in sd_)
        s_all0 = [(f32(gt), f32(gt), f32(0.0), f32(sd_[0][3]), f32(0.0))] + [
            (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd_[1:]
        ]
        s_udc = [tuple(f32(v) for v in s) for s in sd_]
        s_all0_6 = [(f32(6.0 * gt), f32(6.0 * gt), f32(0.0), f32(sd_[0][3]), f32(0.0))] + [
            (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd_[1:]
        ]
        s_eq = [(f32(gt**0.25), f32(gt**0.25), f32(0.0), f32(sd_[0][3]), f32(0.0))] + [
            (f32(gt**0.25), f32((gt**0.25) * s[1] / s[0]), f32(gt**0.25), f32(s[3]), f32(s[4])) for s in sd_[1:]
        ]
        for nm, secs, u_in in [
            ("all_on_s0", s_all0, up5),
            ("all_on_s0_6in", s_all0_6, up5_no6),
            ("unity_DC", s_udc, up5),
            ("eq_g", s_eq, up5),
        ]:
            best = (0.0, None, None)
            for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (3, 1, 2, 0), (1, 2, 3, 0), (0, 1, 2, 3), (0, 3, 2, 1)]:
                q = run_t3(lib_bq, [secs[i] for i in perm], u_in, 512)
                st = oracle.compare_f32(m2_sys5, q)
                if st["snr_db"] > best[0]:
                    best = (st["snr_db"], st["max_abs"], perm)
            print(f"  {tag:7s} {nm:14s}: best snr={best[0]:6.2f} dB, max_abs={best[1]:.3e}, perm={best[2]}")

    # 2. Check impulse [128:1024] corr(m2_1 - f64, q1 - f64) across ALL 24 perms x scalings of NAIVE-u!
    print("\n=== 2. Check impulse tail corr(m2_1 - f64, q1 - f64) across perms & scalings ===")
    N_imp = 1024
    s_imp = array.array("f", [0.0] * (N_imp * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm_i = array.array("f", [0.0] * N_imp); xm_i[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2
    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    yl_1 = run_t3(lib_bq, lp4, xm_i, 1)
    up_1 = array.array("f", [0.0] * N_imp)
    for k in range(0, N_imp, 6): up_1[k] = f32(6.0 * yl_1[k])

    q_f64 = sosfilt(sos_nv_f64, np.array(up_1, dtype=np.float64))
    e_ora = m2_1 - q_f64

    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    s_udc = [tuple(f32(v) for v in s) for s in sd]
    s_eq = [(f32(g_tot**0.25), f32(g_tot**0.25), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(g_tot**0.25), f32((g_tot**0.25) * s[1] / s[0]), f32(g_tot**0.25), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    rows = []
    for nm, secs in [("all_on_s0", s_all0), ("unity_DC", s_udc), ("eq_g", s_eq)]:
        for perm in itertools.permutations([0, 1, 2, 3]):
            q1 = np.array(run_t3(lib_bq, [secs[i] for i in perm], up_1, 1), dtype=np.float64)
            s_full = 10 * np.log10(np.sum(m2_1**2) / np.sum((m2_1 - q1)**2))
            s_tail = 10 * np.log10(np.sum(m2_1[512:]**2) / np.sum((m2_1[512:] - q1[512:])**2))
            eq = q1 - q_f64
            c_mid = np.dot(e_ora[128:512], eq[128:512]) / (np.linalg.norm(e_ora[128:512]) * np.linalg.norm(eq[128:512]))
            c_tail = np.dot(e_ora[512:], eq[512:]) / (np.linalg.norm(e_ora[512:]) * np.linalg.norm(eq[512:]))
            rows.append((s_full, s_tail, c_mid, c_tail, nm, perm))
    rows.sort(reverse=True)
    for r in rows[:12]:
        print(f"  {r[4]:9s} perm={r[5]}: full={r[0]:6.2f} tail={r[1]:6.2f} dB | c_mid={r[2]:+.4f} c_tail={r[3]:+.4f}")


if __name__ == "__main__":
    main()
