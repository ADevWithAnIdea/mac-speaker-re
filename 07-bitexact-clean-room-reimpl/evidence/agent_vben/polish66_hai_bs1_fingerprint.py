import array
import ctypes
import itertools
import math
import subprocess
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
from polish22_antoniou_ellip import design_antoniou_ellip

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]

# Also compile DF-I, DF-II, TDF-II(alt FMA orders) at bs=1 to test if bs=1 engine differs!
C_SRC = SCRATCH / "bq_forms_bs1.c"
DYLIB = SCRATCH / "libbq_forms_bs1.dylib"
C_SRC.write_text(r"""
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* form 0: TDF-II LsmBiquad (fma) */
/* form 1: TDF-II non-FMA */
/* form 2: DF-I non-FMA */
/* form 3: DF-I FMA */
/* form 4: DF-II non-FMA */
/* form 5: DF-II FMA */
/* form 6: TDF-II (z1 = b1*x + z2 - a1*y) */
void run_form_bs1(const float *c5, size_t M, const float *in, float *out, size_t N, int form) {
    float *buf = (float *)malloc(N * sizeof(float));
    memcpy(buf, in, N * sizeof(float));
    for (size_t m = 0; m < M; m++) {
        float b0 = c5[5*m+0], b1 = c5[5*m+1], b2 = c5[5*m+2], a1 = c5[5*m+3], a2 = c5[5*m+4];
        float z1 = 0.0f, z2 = 0.0f, x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float x = buf[i], y;
            if (form == 0) {
                y = fmaf(b0, x, z1);
                z1 = fmaf(-a1, y, fmaf(b1, x, z2));
                z2 = fmaf(b2, x, -a2 * y);
            } else if (form == 1) {
                y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
            } else if (form == 2) {
                y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            } else if (form == 3) {
                y = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * x))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            } else if (form == 4) {
                float w = x - a1 * z1 - a2 * z2;
                y = b0 * w + b1 * z1 + b2 * z2;
                z2 = z1; z1 = w;
            } else if (form == 5) {
                float w = fmaf(-a2, z2, fmaf(-a1, z1, x));
                y = fmaf(b2, z2, fmaf(b1, z1, b0 * w));
                z2 = z1; z1 = w;
            } else {
                y = b0 * x + z1;
                z1 = (b1 * x + z2) - a1 * y;
                z2 = b2 * x - a2 * y;
            }
            buf[i] = y;
        }
    }
    memcpy(out, buf, N * sizeof(float));
    free(buf);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-lm", "-o", str(DYLIB)], check=True)
lib_f = ctypes.CDLL(str(DYLIB))
lib_f.run_form_bs1.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_int]


def run_form(secs, x, form):
    flat = array.array("f")
    for s in secs: flat.extend(s)
    n = len(x)
    out = array.array("f", [0.0]) * n
    lib_f.run_form_bs1((ctypes.c_float * len(flat)).from_buffer(flat), len(secs), (ctypes.c_float * n).from_buffer(x), (ctypes.c_float * n).from_buffer(out), n, form)
    return out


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

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    up1 = array.array("f", [0.0]) * N
    up1_no6 = array.array("f", [0.0]) * N
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k])
        up1_no6[k] = yl1[k]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    # Build f32-quantized reference in f64 (using Antoniou NAIVE-u all_on_s0)
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    sos_f32_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in s_all0], dtype=np.float64)
    y_f64 = sosfilt(sos_f32_d, np.array(up1, dtype=np.float64))
    e_ora = m2_1 - y_f64
    print(f"||e_ora|| = {np.linalg.norm(e_ora):.3e} (ora vs f64_same_f32_coeffs SNR = {10*np.log10(np.sum(m2_1**2)/np.sum(e_ora**2)):.2f} dB)")

    # 1. Test ALL 7 biquad forms at bs=1 on (3, 2, 1, 0) and (2, 3, 1, 0) and (0, 1, 2, 3)!
    print("\n=== 1. Biquad forms at bs=1 (all_on_s0) ===")
    fnames = ["0:TDF2_fma", "1:TDF2_nofma", "2:DF1_nofma", "3:DF1_fma", "4:DF2_nofma", "5:DF2_fma", "6:TDF2_alt"]
    for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3)]:
        cand = [s_all0[i] for i in perm]
        for fm in range(7):
            q = np.array(run_form(cand, up1, fm), dtype=np.float64)
            eq = q - y_f64
            c = np.dot(e_ora, eq) / (np.linalg.norm(e_ora) * np.linalg.norm(eq))
            snr = 10 * np.log10(np.sum(m2_1**2) / np.sum((m2_1 - q)**2))
            if fm in (0, 2, 4) or c > 0.3:
                print(f"  perm={perm} {fnames[fm]:12s}: corr(e_ora, e_q)={c:+.5f}, ||e_q||={np.linalg.norm(eq):.3e}, snr={snr:6.2f} dB")

    # 2. Sweep ALL 6 pole-zero pairings x ALL 24 perms x 6 gain scalings with TDF2_fma (form 0) on corr(e_ora, e_q)!
    print("\n=== 2. Exhaustive sweep (6 pairings x 24 perms x 5 scalings) for corr(e_ora, e_q) at bs=1 ===")
    a_list = [(sd[i][3], sd[i][4]) for i in (1, 2, 3)]
    z_list = [sd[i][1] / sd[i][0] for i in (1, 2, 3)]
    a1_0 = sd[0][3]
    rows = []
    for zperm in itertools.permutations([0, 1, 2]):
        for scale in ("on_s0", "on_s1", "on_s2", "on_s3", "unity_DC", "eq_g", "on_s0_6in"):
            fold6 = (scale == "on_s0_6in")
            u_in = up1_no6 if fold6 else up1
            secs = []
            if scale == "unity_DC":
                g0 = (1.0 + a1_0) / 2.0
                secs.append((f32(g0), f32(g0), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    gj = (1.0 + a1 + a2) / (2.0 + b1)
                    secs.append((f32(gj), f32(gj * b1), f32(gj), f32(a1), f32(a2)))
            elif scale == "eq_g":
                g4 = g_tot ** 0.25
                secs.append((f32(g4), f32(g4), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    secs.append((f32(g4), f32(g4 * b1), f32(g4), f32(a1), f32(a2)))
            else:
                idx_g = int(scale[4])
                mul = 6.0 * g_tot if fold6 else g_tot
                if idx_g == 0:
                    secs.append((f32(mul), f32(mul), f32(0.0), f32(a1_0), f32(0.0)))
                else:
                    secs.append((f32(1.0), f32(1.0), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    if idx + 1 == idx_g:
                        secs.append((f32(mul), f32(mul * b1), f32(mul), f32(a1), f32(a2)))
                    else:
                        secs.append((f32(1.0), f32(b1), f32(1.0), f32(a1), f32(a2)))
            for perm in itertools.permutations([0, 1, 2, 3]):
                cand = [secs[i] for i in perm]
                q = np.array(run_form(cand, u_in, 0), dtype=np.float64)
                eq = q - y_f64
                c = np.dot(e_ora, eq) / (np.linalg.norm(e_ora) * np.linalg.norm(eq))
                snr = 10 * np.log10(np.sum(m2_1**2) / np.sum((m2_1 - q)**2))
                rows.append((c, snr, np.linalg.norm(eq) / np.linalg.norm(e_ora), scale, zperm, perm))
    rows.sort(reverse=True)
    for r in rows[:15]:
        print(f"  {r[3]:9s} zp={r[4]} perm={r[5]}: corr={r[0]:+.5f} (r={r[2]:.3f}) | snr={r[1]:6.2f} dB")


if __name__ == "__main__":
    main()
