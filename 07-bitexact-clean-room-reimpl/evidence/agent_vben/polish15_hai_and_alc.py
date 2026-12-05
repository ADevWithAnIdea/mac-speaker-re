import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def main():
    # =========================================================================
    # 1. Check ALL 24 permutations' corr(do_51, dq_51) & corr(do_41, dq_41) + check norm of H_AI-only bs delta!
    # =========================================================================
    rng = np.random.default_rng(777)
    N = 2048
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2_1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_4 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)
    m2_5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float64)

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl4 = run_t3(lib_bq, lp4, xm, 4)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    f64_1 = sosfilt(sos_sc, np.array(up1, dtype=np.float64))
    f64_4 = sosfilt(sos_sc, np.array(up4, dtype=np.float64))
    f64_5 = sosfilt(sos_sc, np.array(up5, dtype=np.float64))
    do_51 = (m2_5 - m2_1) - (f64_5 - f64_1)
    do_41 = (m2_4 - m2_1) - (f64_4 - f64_1)

    sc_f32 = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    print("=== 1. Check H_AI-only bs delta (same input up1 into bs=1 vs bs=512) ===")
    for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (3, 1, 2, 0), (1, 2, 3, 0)]:
        cand = [sc_f32[i] for i in perm]
        q1 = np.array(run_t3(lib_bq, cand, up1, 1), dtype=np.float64)
        q4 = np.array(run_t3(lib_bq, cand, up4, 4), dtype=np.float64)
        q5 = np.array(run_t3(lib_bq, cand, up5, 512), dtype=np.float64)
        q5_same = np.array(run_t3(lib_bq, cand, up1, 512), dtype=np.float64)
        dq51 = (q5 - q1) - (f64_5 - f64_1)
        dq41 = (q4 - q1) - (f64_4 - f64_1)
        c51 = np.dot(do_51, dq51) / (np.linalg.norm(do_51) * np.linalg.norm(dq51))
        c41 = np.dot(do_41, dq41) / (np.linalg.norm(do_41) * np.linalg.norm(dq41))
        print(f"  perm={perm}: c51={c51:+.5f} c41={c41:+.5f} ||dq51||={np.linalg.norm(dq51):.3e} ||q5_same-q1||={np.linalg.norm(q5_same-q1):.3e}")

    # =========================================================================
    # 2. Check WHY c51 is +0.93 for (3,2,1,0) vs what (0,1,2,3) gives!
    #    ALSO test if H_AI is `biquad` WITHOUT FMA (plain mul+add) or with 2nd-order H_AI in double!
    # =========================================================================
    # Build quick C test for non-FMA t3!
    c_src = SCRATCH / "alc_nld_polish.c"
    dylib = SCRATCH / "libalc_nld_polish.dylib"
    c_src.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* Test ALC envelope update formulas in float32! */
/* mode 0: s = s + a * (x - s)  [non-FMA] */
/* mode 1: s = fmaf(a, x - s, s) */
/* mode 2: s = b * s + a * x    [b = 1 - a] */
/* mode 3: s = fmaf(b, s, a * x) */
void run_alc_env(
    const float *x, float *out, size_t n,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, int mode
) {
    float s1 = 0.001f, s2 = 0.001f;
    int hold = H;
    for (size_t k = 0; k < n; k++) {
        float ax = fabsf(x[k]);
        float s1_old = s1;
        if (ax > s1) {
            if (mode == 0)      s1 = s1 + a_att * (ax - s1);
            else if (mode == 1) s1 = fmaf(a_att, ax - s1, s1);
            else if (mode == 2) s1 = b_att * s1 + a_att * ax;
            else                s1 = fmaf(b_att, s1, a_att * ax);

            int fast2 = (s1_old > s2);
            float a2 = fast2 ? a_att : a_rel;
            float b2 = fast2 ? b_att : b_rel;
            if (mode == 0)      s2 = s2 + a2 * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a2, s1 - s2, s2);
            else if (mode == 2) s2 = b2 * s2 + a2 * s1;
            else                s2 = fmaf(b2, s2, a2 * s1);
            hold = H;
        } else {
            if (hold > 0) {
                if (ax > th * s1) hold = H;
                else hold--;
            } else {
                if (mode == 0)      s1 = s1 + a_rel * (ax - s1);
                else if (mode == 1) s1 = fmaf(a_rel, ax - s1, s1);
                else if (mode == 2) s1 = b_rel * s1 + a_rel * ax;
                else                s1 = fmaf(b_rel, s1, a_rel * ax);
            }
            if (mode == 0)      s2 = s2 + a_rel * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a_rel, s1 - s2, s2);
            else if (mode == 2) s2 = b_rel * s2 + a_rel * s1;
            else                s2 = fmaf(b_rel, s2, a_rel * s1);
        }
        out[k] = s2;
    }
}
""")
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-lm", "-o", str(dylib)], check=True)
    lib_p = ctypes.CDLL(str(dylib))
    lib_p.run_alc_env.argtypes = [
        _f32p, _f32p, ctypes.c_size_t,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ]

    # Test ALC modes & (a_rel, b_rel) formulas on speech & system_sounds (Mon=3, ALC=1, first 96000 fr)!
    from stages.stage02_virtbass import design_butt_hp_f32, design_butt_lp_f32, design_elliptic_ai_f32
    fc = 119.65323638916016; f_hi = 374.98126220703125
    lp4_st = butt_lp_exact(fc, 4) * 2
    hp8 = design_butt_hp_f32(fc, 3, 8000.0)
    lp8 = design_butt_lp_f32(f_hi, 3, 8000.0)
    ell = design_elliptic_ai_f32()

    print("\n=== 2. Test ALC 1-pole float32 formula & coeff variants (Mon=3, ALC=1, 2.0s speech & system_sounds) ===")
    caps = {}
    for cap in ("speech_v100_Poff", "system_sounds_v100_Poff", "music_synth_v100_Poff"):
        x = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")[:96000 * 2]
        oo = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        inL, inR = oracle.deinterleave(x, 2)
        N_ = len(inL); K_ = (N_ + 5) // 6
        xm_ = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N_)])
        yl_ = run_t3(lib_bq, lp4_st, xm_, 512)
        y8_ = array.array("f", [yl_[6 * k] for k in range(K_)])
        caps[cap] = (N_, K_, oo, y8_)

    def test_alc(a_att, b_att, a_rel, b_rel, H, mode, label):
        res = []
        for cap, (N_, K_, oo, y8_) in caps.items():
            ei = array.array("f", [0.0]) * K_
            lib_p.run_alc_env((ctypes.c_float * K_).from_buffer(y8_), (ctypes.c_float * K_).from_buffer(ei), K_, a_att, b_att, a_rel, b_rel, H, 0.9, mode)
            u8 = array.array("f", [0.0]) * K_
            for k in range(K_):
                u = f32(y8_[k] / (ei[k] if ei[k] > 0.05 else 0.05))
                if u > 1.2: u = 1.2
                elif u < -1.2: u = -1.2
                u8[k] = f32(3.8 * libm.tanhf(ctypes.c_float(f32(0.8 * u))))
            sp = run_t3(lib_bq, hp8 + hp8 + lp8, u8, 85)
            spd = array.array("f", [0.0] + [f32(-v) for v in sp[:-1]])
            eo = array.array("f", [0.0]) * K_
            lib_p.run_alc_env((ctypes.c_float * K_).from_buffer(spd), (ctypes.c_float * K_).from_buffer(eo), K_, a_att, b_att, a_rel, b_rel, H, 0.9, mode)
            sg = array.array("f", [f32(spd[k] * f32(ei[k] / (eo[k] if eo[k] > 0.05 else 0.05))) for k in range(K_)])
            w2 = run_t3(lib_bq, lp8, sg, 85)
            wet = array.array("f", [0.0] + list(w2[:-1]))
            up = array.array("f", [0.0]) * N_
            for k in range(K_): up[6 * k] = f32(6.0 * wet[k])
            pred = run_t3(lib_bq, ell, up, 512)
            res.append(f"{cap[:6]}:{oracle.compare_f32(oo, pred)['snr_db']:6.2f}")
        print(f"  {label:38s}: " + " | ".join(res))

    ba_d = f32(math.exp(-2.5)); aa_d = f32(1.0 - math.exp(-2.5))
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_d = f32(math.exp(-1.0 / 4000.0)); ar_d = f32(1.0 - math.exp(-1.0 / 4000.0))
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    for mode, mname in [(0, "s+a*(x-s)"), (1, "fma(a,x-s,s)"), (2, "b*s+a*x"), (3, "fma(b,s,a*x)")]:
        test_alc(aa_d, ba_d, ar_d, br_d, 4001, mode, f"f64->f32 {mname} (H=4001)")
        test_alc(aa_f, ba_f, ar_f, br_f, 4001, mode, f"f32_expf {mname} (H=4001)")


if __name__ == "__main__":
    main()
