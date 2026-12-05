import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt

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
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    cand0 = [s_all0[i] for i in (3, 2, 1, 0)]

    N_imp = 1024
    s_imp = array.array("f", [0.0] * (N_imp * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm_i = array.array("f", [0.0] * N_imp); xm_i[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2
    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    yl_1 = run_t3(lib_bq, lp4, xm_i, 1)
    up_1 = array.array("f", [0.0] * N_imp)
    for k in range(0, N_imp, 6): up_1[k] = f32(6.0 * yl_1[k])

    q1 = np.array(run_t3(lib_bq, cand0, up_1, 1), dtype=np.float64)
    # Also compute exact float64 reference using the SAME float32 quantized coeffs of cand0!
    sos_f32_in_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in cand0], dtype=np.float64)
    q_f64 = sosfilt(sos_f32_in_f64, np.array(up_1, dtype=np.float64))

    print("=== 1. Compare oracle m2_1, m2_5, our t3 q1, and EXACT f64(same f32 coeffs) q_f64! ===")
    for a, b in [(0, 64), (64, 128), (128, 256), (256, 512), (512, 1024)]:
        s_ora_q1 = 10 * np.log10(np.sum(m2_1[a:b]**2) / np.sum((m2_1[a:b] - q1[a:b])**2))
        s_ora_f64 = 10 * np.log10(np.sum(m2_1[a:b]**2) / np.sum((m2_1[a:b] - q_f64[a:b])**2))
        s_q1_f64 = 10 * np.log10(np.sum(q_f64[a:b]**2) / np.sum((q1[a:b] - q_f64[a:b])**2))
        s_m1_m5 = 10 * np.log10(np.sum(m2_1[a:b]**2) / np.sum((m2_1[a:b] - m2_5[a:b])**2))
        print(f"  [{a:3d}:{b:4d}] rms={np.sqrt(np.mean(m2_1[a:b]**2)):.2e} | ora-q1={s_ora_q1:6.2f} | ora-f64={s_ora_f64:6.2f} | q1-f64={s_q1_f64:6.2f} | m1-m5={s_m1_m5:6.2f} dB")

    # 2. Check the EXACT error (m2_1 - q_f64) vs (q1 - q_f64) in [512:1024]!
    e_ora = m2_1 - q_f64
    e_q1 = q1 - q_f64
    for a, b in [(128, 256), (256, 512), (512, 1024)]:
        c = np.dot(e_ora[a:b], e_q1[a:b]) / (np.linalg.norm(e_ora[a:b]) * np.linalg.norm(e_q1[a:b]))
        print(f"  [{a:3d}:{b:4d}] corr(m2_1-f64, q1-f64) = {c:+.5f}, ||e_ora||={np.linalg.norm(e_ora[a:b]):.3e}, ||e_q1||={np.linalg.norm(e_q1[a:b]):.3e}")

    # 3. Check if m2_1 has a DIFFERENT pole in [512:1024] by doing exact 2-tap LP on m2_1[550:950] vs q_f64[550:950]!
    for nm, sig in [("oracle m2_1", m2_1), ("oracle m2_5", m2_5), ("our q1", q1), ("exact f64", q_f64)]:
        M = np.column_stack([-sig[549:949], -sig[548:948]])
        y = sig[550:950]
        a, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
        res_rms = np.sqrt(np.mean((M @ a - y)**2))
        print(f"  2-tap LP [550:950] {nm:12s}: a1={a[0]:+.10f} ({f32hex(a[0])}, ulp={ulp_diff(a[0], cand0[0][3]):+3d}) a2={a[1]:+.10f} ({f32hex(a[1])}, ulp={ulp_diff(a[1], cand0[0][4]):+3d}) res={res_rms:.2e}")


if __name__ == "__main__":
    main()
