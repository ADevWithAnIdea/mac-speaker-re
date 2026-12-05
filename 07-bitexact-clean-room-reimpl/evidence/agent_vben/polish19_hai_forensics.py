import array
import ctypes
import itertools
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


# Compile 4 variants of t3: (fma vs nofma) x (f64 vs f32 Toeplitz table)!
C_SRC = SCRATCH / "t3_variants.c"
DYLIB = SCRATCH / "libt3_variants.dylib"
C_SRC.write_text(r"""
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float s1, s2;
} Bq;

static void init_bq(Bq *q, float b0, float b1, float b2, float a1, float a2, int f32_tbl) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    q->s1 = 0.0f; q->s2 = 0.0f;
    if (!f32_tbl) {
        double db0=b0, db1=b1, db2=b2, da1=a1, da2=a2;
        double h[8], c1[8], c2[8];
        h[0] = db0;
        h[1] = db1 - da1 * h[0];
        for (int k = 2; k < 8; k++) h[k] = (k == 2 ? db2 : 0.0) - da1 * h[k-1] - da2 * h[k-2];
        c1[0] = 1.0; c1[1] = -da1;
        for (int k = 2; k < 8; k++) c1[k] = -da1 * c1[k-1] - da2 * c1[k-2];
        c2[0] = 0.0; c2[1] = 1.0;
        for (int k = 2; k < 8; k++) c2[k] = -da1 * c2[k-1] - da2 * c2[k-2];
        for (int k = 0; k < 8; k++) { q->H[k] = (float)h[k]; q->C1[k] = (float)c1[k]; q->C2[k] = (float)c2[k]; }
    } else {
        float h[8], c1[8], c2[8];
        h[0] = b0;
        h[1] = b1 - a1 * h[0];
        for (int k = 2; k < 8; k++) h[k] = (k == 2 ? b2 : 0.0f) - a1 * h[k-1] - a2 * h[k-2];
        c1[0] = 1.0f; c1[1] = -a1;
        for (int k = 2; k < 8; k++) c1[k] = -a1 * c1[k-1] - a2 * c1[k-2];
        c2[0] = 0.0f; c2[1] = 1.0f;
        for (int k = 2; k < 8; k++) c2[k] = -a1 * c2[k-1] - a2 * c2[k-2];
        for (int k = 0; k < 8; k++) { q->H[k] = h[k]; q->C1[k] = c1[k]; q->C2[k] = c2[k]; }
    }
}

static inline float mac(float a, float b, float c, int use_fma) {
    return use_fma ? fmaf(a, b, c) : (a * b + c);
}

static void proc_bq(Bq *q, const float *x, float *y, size_t n, int use_fma) {
    const float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    const float *H = q->H, *C1 = q->C1, *C2 = q->C2;
    float z1 = q->s1, z2 = q->s2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = mac(H[k - j], xb[j], acc, use_fma);
            acc = mac(C1[k], z1, acc, use_fma);
            acc = mac(C2[k], z2, acc, use_fma);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = mac(H[k - 1], xb[1], A, use_fma);
            A = mac(H[k - 2], xb[2], A, use_fma);
            A = mac(H[k - 3], xb[3], A, use_fma);
            A = mac(C1[k], z1, A, use_fma);
            float B = H[k - 4] * xb[4];
            B = mac(C2[k], z2, B, use_fma);
            if (k >= 5) B = mac(H[k - 5], xb[5], B, use_fma);
            if (k >= 6) B = mac(H[k - 6], xb[6], B, use_fma);
            if (k >= 7) B = mac(H[k - 7], xb[7], B, use_fma);
            yb[k] = A + B;
        }
        z1 = mac(-a1, yb[7], mac(-a2, yb[6], mac(b1, xb[7], b2 * xb[6], use_fma), use_fma), use_fma);
        z2 = mac(-a2, yb[7], b2 * xb[7], use_fma);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = mac(H[k - j], xb[j], acc, use_fma);
            acc = mac(C1[k], z1, acc, use_fma);
            acc = mac(C2[k], z2, acc, use_fma);
            yb[k] = acc;
        }
        z1 = mac(-a1, yb[3], mac(-a2, yb[2], mac(b1, xb[3], b2 * xb[2], use_fma), use_fma), use_fma);
        z2 = mac(-a2, yb[3], b2 * xb[3], use_fma);
        i += 4;
    }
    while (i < n) {
        float xi = x[i];
        float out = mac(b0, xi, z1, use_fma);
        z1 = mac(-a1, out, mac(b1, xi, z2, use_fma), use_fma);
        z2 = mac(b2, xi, -a2 * out, use_fma);
        y[i] = out;
        i++;
    }
    q->s1 = z1; q->s2 = z2;
}

void run_cascade(
    const float *coeffs, size_t nsec,
    const float *in, float *out, size_t n, size_t bs,
    int use_fma, int f32_tbl
) {
    Bq *qs = (Bq *)calloc(nsec, sizeof(Bq));
    for (size_t s = 0; s < nsec; s++)
        init_bq(&qs[s], coeffs[5*s], coeffs[5*s+1], coeffs[5*s+2], coeffs[5*s+3], coeffs[5*s+4], f32_tbl);
    float *tmp_a = (float *)malloc(bs * sizeof(float));
    float *tmp_b = (float *)malloc(bs * sizeof(float));
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        for (size_t k = 0; k < m; k++) tmp_a[k] = in[pos + k];
        for (size_t s = 0; s < nsec; s++) {
            proc_bq(&qs[s], tmp_a, tmp_b, m, use_fma);
            float *sw = tmp_a; tmp_a = tmp_b; tmp_b = sw;
        }
        for (size_t k = 0; k < m; k++) out[pos + k] = tmp_a[k];
    }
    free(tmp_a); free(tmp_b);
    free(qs);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-lm", "-o", str(DYLIB)], check=True)
lib_v = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_v.run_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]


def run_var(secs, x, bs, use_fma=1, f32_tbl=0):
    flat = array.array("f")
    for s in secs:
        flat.extend(s)
    n = len(x)
    out = array.array("f", [0.0]) * n
    lib_v.run_cascade(
        (ctypes.c_float * len(flat)).from_buffer(flat), len(secs),
        (ctypes.c_float * n).from_buffer(x),
        (ctypes.c_float * n).from_buffer(out),
        n, bs, use_fma, f32_tbl,
    )
    return out


def main():
    rng = np.random.default_rng(777)
    N = 4096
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
    yl1 = run_var(lp4, xm, 1, 1, 0)
    yl4 = run_var(lp4, xm, 4, 1, 0)
    yl5 = run_var(lp4, xm, 512, 1, 0)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    f64_1 = sosfilt(sos_sc, np.array(up1, dtype=np.float64))
    f64_4 = sosfilt(sos_sc, np.array(up4, dtype=np.float64))
    f64_5 = sosfilt(sos_sc, np.array(up5, dtype=np.float64))
    m1n = np.array(m2_1, dtype=np.float64); m4n = np.array(m2_4, dtype=np.float64); m5n = np.array(m2_5, dtype=np.float64)
    do51 = (m5n - m1n) - (f64_5 - f64_1)
    do41 = (m4n - m1n) - (f64_4 - f64_1)

    # 1. Test ALL 4 engine variants (fma/nofma x f64/f32 table) on scipy all_on_s0 (3,2,1,0)!
    sc_all = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    print("=== 1. t3 engine variants on scipy all_on_s0 perm=(3,2,1,0) ===")
    cand = [sc_all[i] for i in (3, 2, 1, 0)]
    for use_fma, f32_tbl in [(1, 0), (0, 0), (1, 1), (0, 1)]:
        q1 = np.array(run_var(cand, up1, 1, use_fma, f32_tbl), dtype=np.float64)
        q4 = np.array(run_var(cand, up4, 4, use_fma, f32_tbl), dtype=np.float64)
        q5 = np.array(run_var(cand, up5, 512, use_fma, f32_tbl), dtype=np.float64)
        dq51 = (q5 - q1) - (f64_5 - f64_1)
        dq41 = (q4 - q1) - (f64_4 - f64_1)
        c51 = np.dot(do51, dq51) / (np.linalg.norm(do51) * np.linalg.norm(dq51))
        c41 = np.dot(do41, dq41) / (np.linalg.norm(do41) * np.linalg.norm(dq41))
        r51 = np.linalg.norm(dq51) / np.linalg.norm(do51)
        s1 = 10 * np.log10(np.sum(m1n**2) / np.sum((m1n - q1)**2))
        s5 = 10 * np.log10(np.sum(m5n**2) / np.sum((m5n - q5)**2))
        print(f"  fma={use_fma} f32_tbl={f32_tbl}: c51={c51:+.5f} (r={r51:.3f}) c41={c41:+.5f} | bs1={s1:.2f} bs512={s5:.2f} dB")

    # 2. Test ALL 6 pole-zero pairings x ALL 24 permutations with unity_DC AND all_on_s0!
    print("\n=== 2. Top 10 (pairing, perm, scaling) by c51 + c41 ===")
    # Extract the 3 poles (a1, a2) and 3 zeros (b1) + real section s0 from sos_sc
    a_list = [(sos_sc[i, 4], sos_sc[i, 5]) for i in (1, 2, 3)]
    z_list = [sos_sc[i, 1] for i in (1, 2, 3)]
    g0 = sos_sc[0, 0]; a1_0 = sos_sc[0, 4]
    results = []
    for zperm in itertools.permutations([0, 1, 2]):
        for scale in ("all_on_s0", "unity_DC", "eq_g"):
            secs = []
            if scale == "all_on_s0":
                secs.append((f32(g0), f32(g0), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    secs.append((f32(1.0), f32(b1), f32(1.0), f32(a1), f32(a2)))
            elif scale == "unity_DC":
                g_0 = (1.0 + a1_0) / 2.0
                secs.append((f32(g_0), f32(g_0), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    gj = (1.0 + a1 + a2) / (2.0 + b1)
                    secs.append((f32(gj), f32(gj * b1), f32(gj), f32(a1), f32(a2)))
            else:
                g4 = g0 ** 0.25
                secs.append((f32(g4), f32(g4), f32(0.0), f32(a1_0), f32(0.0)))
                for idx in range(3):
                    a1, a2 = a_list[idx]; b1 = z_list[zperm[idx]]
                    secs.append((f32(g4), f32(g4 * b1), f32(g4), f32(a1), f32(a2)))
            for perm in itertools.permutations([0, 1, 2, 3]):
                cand = [secs[i] for i in perm]
                q1 = np.array(run_var(cand, up1, 1, 1, 0), dtype=np.float64)
                q4 = np.array(run_var(cand, up4, 4, 1, 0), dtype=np.float64)
                q5 = np.array(run_var(cand, up5, 512, 1, 0), dtype=np.float64)
                dq51 = (q5 - q1) - (f64_5 - f64_1)
                dq41 = (q4 - q1) - (f64_4 - f64_1)
                c51 = np.dot(do51, dq51) / (np.linalg.norm(do51) * np.linalg.norm(dq51))
                c41 = np.dot(do41, dq41) / (np.linalg.norm(do41) * np.linalg.norm(dq41))
                r51 = np.linalg.norm(dq51) / np.linalg.norm(do51)
                s5 = 10 * np.log10(np.sum(m5n**2) / np.sum((m5n - q5)**2))
                s1 = 10 * np.log10(np.sum(m1n**2) / np.sum((m1n - q1)**2))
                results.append((c51 + c41, c51, c41, r51, s1, s5, scale, zperm, perm))
    results.sort(reverse=True)
    for row in results[:12]:
        _, c51, c41, r51, s1, s5, scale, zperm, perm = row
        print(f"  {scale:9s} zp={zperm} perm={perm}: c51={c51:+.5f} (r={r51:.3f}) c41={c41:+.5f} | bs1={s1:6.2f} bs512={s5:6.2f} dB")

    # 3. Also check if decimal-rounded coefficients (%.5f, %.6f, %.7f, %.6g, %.7g) explain h[0] = 0x37ace4e5!
    print("\n=== 3. Check decimal-rounded scipy coefficients on impulse h[0..5] & white noise ===")
    # Get oracle impulse h[0..5]
    s_imp = array.array("f", [0.0] * (64 * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    m2_imp = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    xm_i = array.array("f", [0.0] * 64); xm_i[0] = 1.0
    yl_i = run_var(lp4, xm_i, 1, 1, 0)
    up_i = array.array("f", [0.0] * 64)
    for k in range(0, 64, 6): up_i[k] = f32(6.0 * yl_i[k])
    print("  Oracle m2_imp[0..5]:", [f32hex(m2_imp[k]) for k in range(6)])
    for scale in ("all_on_s0", "unity_DC", "eq_g"):
        # build f64 secs
        f64_secs = []
        if scale == "all_on_s0":
            f64_secs.append((g0, g0, 0.0, a1_0, 0.0))
            for idx in range(3):
                a1, a2 = a_list[idx]; b1 = z_list[idx]
                f64_secs.append((1.0, b1, 1.0, a1, a2))
        elif scale == "unity_DC":
            g_0 = (1.0 + a1_0) / 2.0
            f64_secs.append((g_0, g_0, 0.0, a1_0, 0.0))
            for idx in range(3):
                a1, a2 = a_list[idx]; b1 = z_list[idx]
                gj = (1.0 + a1 + a2) / (2.0 + b1)
                f64_secs.append((gj, gj * b1, gj, a1, a2))
        else:
            g4 = g0 ** 0.25
            f64_secs.append((g4, g4, 0.0, a1_0, 0.0))
            for idx in range(3):
                a1, a2 = a_list[idx]; b1 = z_list[idx]
                f64_secs.append((g4, g4 * b1, g4, a1, a2))
        for fmt in ["%.5g", "%.6g", "%.7g", "%.8g", "%.6f", "%.7f", "%.8f"]:
            rsecs = [tuple(f32(float(fmt % v)) for v in s) for s in f64_secs]
            cand = [rsecs[i] for i in (3, 2, 1, 0)]
            qi = run_var(cand, up_i, 1, 1, 0)
            q5 = run_var(cand, up5, 512, 1, 0)
            u0 = ulp_diff(qi[0], m2_imp[0])
            s5 = oracle.compare_f32(m2_5, q5)["snr_db"]
            if s5 > 114.0 or abs(u0) <= 5:
                print(f"  {scale:9s} {fmt:5s}: u0={u0:+4d}, imp_ulps={[ulp_diff(qi[k], m2_imp[k]) for k in range(6)]}, wn_bs512={s5:.2f} dB")


if __name__ == "__main__":
    main()
