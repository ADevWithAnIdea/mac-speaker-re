import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp, snr_db


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]
def add_ulp(x, d): return hex_to_f32(f32_to_hex(x) + d)


def main():
    sr, N = 48000.0, 4096
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 0.25])
    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    yl1 = run_vdsp(lp4, wn, 1)
    up1 = array.array("f", [0.0] * N)
    up1_no6 = array.array("f", [0.0] * N)
    for i in range(0, N, 6):
        up1[i] = f32(6.0 * yl1[i])
        up1_no6[i] = yl1[i]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    unit_b = [(1.0, f32(s[1]/s[0]), 0.0 if i == 0 else 1.0, f32(s[3]), f32(s[4])) for i, s in enumerate(sd)]

    def mk_sos(perm, gm="on_s0"):
        eq = g_tot ** 0.25
        out = []
        for pos, idx in enumerate(perm):
            u = unit_b[idx]
            if gm == "on_s0": g = g_tot if idx == 0 else 1.0
            elif gm == "on_pos0": g = g_tot if pos == 0 else 1.0
            elif gm == "unity_DC": g = sd[idx][0]
            elif gm == "eq_g": g = eq
            elif gm == "fold6_s0": g = 6.0 * g_tot if idx == 0 else 1.0
            out.append((f32(g*u[0]), f32(g*u[1]), f32(g*u[2]), u[3], u[4]))
        return out

    ref_sos = mk_sos((2, 3, 1, 0), "on_s0")
    sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in ref_sos], dtype=np.float64)
    y64 = sosfilt(sos_d, np.array(up1, dtype=np.float64))

    r1 = np.array(run_vdsp(ref_sos, up1, 1), dtype=np.float64)
    r4 = np.array(run_vdsp(ref_sos, up1, 4), dtype=np.float64)
    r8 = np.array(run_vdsp(ref_sos, up1, 8), dtype=np.float64)
    er1 = r1 - y64
    dr41 = r4 - r1
    dr81 = r8 - r1

    # Compare mutations against ref (simulating what oracle vs ref looks like!)
    def test_mut(name, sos, u_in, post6=False):
        m1 = np.array(run_vdsp(sos, u_in, 1), dtype=np.float64)
        m4 = np.array(run_vdsp(sos, u_in, 4), dtype=np.float64)
        m8 = np.array(run_vdsp(sos, u_in, 8), dtype=np.float64)
        if post6:
            m1 = np.array([f32(6.0 * v) for v in m1], dtype=np.float64)
            m4 = np.array([f32(6.0 * v) for v in m4], dtype=np.float64)
            m8 = np.array([f32(6.0 * v) for v in m8], dtype=np.float64)
        em1 = m1 - y64
        dm41 = m4 - m1
        dm81 = m8 - m1
        c1 = np.corrcoef(er1, em1)[0, 1]
        c41 = np.corrcoef(dr41, dm41)[0, 1]
        c81 = np.corrcoef(dr81, dm81)[0, 1]
        print(f"  {name:28s} | bs1_SNR={snr_db(m1, r1):6.2f} bs4_SNR={snr_db(m4, r4):6.2f} bs8_SNR={snr_db(m8, r8):6.2f} | c_bs1={c1:+.4f} c41={c41:+.4f} c81={c81:+.4f}")

    print("=== Synthetic mutation table vs ref=(2,3,1,0) on_s0 (compare to Oracle: bs1=119.8, bs4=119.3, bs8=114.7, c_bs1~0, c41=+0.96, c81=+0.91) ===")
    s_g1 = [list(s) for s in ref_sos]; s_g1[3][0] = add_ulp(s_g1[3][0], -1); s_g1[3][1] = s_g1[3][0]
    test_mut("1. s0.b0 -1 ULP", s_g1, up1)
    s_b1 = [list(s) for s in ref_sos]; s_b1[2][1] = add_ulp(s_b1[2][1], +1)
    test_mut("2. s1.b1 +1 ULP", s_b1, up1)
    s_b2 = [list(s) for s in ref_sos]; s_b2[0][1] = add_ulp(s_b2[0][1], +1)
    test_mut("3. s2.b1 +1 ULP", s_b2, up1)
    s_b3 = [list(s) for s in ref_sos]; s_b3[1][1] = add_ulp(s_b3[1][1], +1)
    test_mut("4. s3.b1 +1 ULP", s_b3, up1)
    s_a1 = [list(s) for s in ref_sos]; s_a1[0][3] = add_ulp(s_a1[0][3], +1); s_a1[0][4] = add_ulp(s_a1[0][4], -2)
    test_mut("5. s2 (da1=+1, da2=-2)", s_a1, up1)
    test_mut("6. perm (3,2,1,0) on_s0", mk_sos((3, 2, 1, 0), "on_s0"), up1)
    test_mut("7. perm (2,3,1,0) unity_DC", mk_sos((2, 3, 1, 0), "unity_DC"), up1)
    test_mut("8. perm (2,3,1,0) on_pos0", mk_sos((2, 3, 1, 0), "on_pos0"), up1)
    test_mut("9. perm (2,3,1,0) eq_g", mk_sos((2, 3, 1, 0), "eq_g"), up1)
    test_mut("10. post6 (2,3,1,0) on_s0", ref_sos, up1_no6, post6=True)
    test_mut("11. fold6 (2,3,1,0)", mk_sos((2, 3, 1, 0), "fold6_s0"), up1_no6)
    test_mut("12. perm (0,1,2,3) on_s0", mk_sos((0, 1, 2, 3), "on_s0"), up1)
    test_mut("13. perm (0,1,2,3) unity_DC", mk_sos((0, 1, 2, 3), "unity_DC"), up1)

    # Also check: what about 2-sec + 2-sec split, or LR4_LP b0_lp formula check!
    print("\n=== Check LR4_LP b0_lp formula variants at fc=60, 119.653, 230 ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        s = design_butt_lp_f32(fc, 2, 48000.0)[0]
        b0, b1, b2, a1, a2 = s
        b0_alt1 = f32(f32(f32(1.0 + a1) + a2) * 0.25)
        b0_alt2 = f32(f32(1.0 + f32(a1 + a2)) * 0.25)
        print(f"  fc={fc:7.2f}: ((1+a2)+a1)/4={f32hex(b0)} | ((1+a1)+a2)/4={f32hex(b0_alt1)} | (1+(a1+a2))/4={f32hex(b0_alt2)}")


if __name__ == "__main__":
    main()
