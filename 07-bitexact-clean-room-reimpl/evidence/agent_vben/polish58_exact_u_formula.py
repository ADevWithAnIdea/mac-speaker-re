import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1

C_SRC = SCRATCH / "u_div_probe.c"
DYLIB = SCRATCH / "libu_div_probe.dylib"
C_SRC.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} LsmBq;

static void bq_init(LsmBq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0.0f; bq->z2 = 0.0f;
    double hd[8], C1d[8], C2d[8], z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -(double)a1;
    C2d[0] = 0.0; C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i - 1] - (double)a2 * C1d[i - 2];
        C2d[i] = -(double)a1 * C2d[i - 1] - (double)a2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i] = (float)hd[i]; bq->C1[i] = (float)C1d[i]; bq->C2[i] = (float)C2d[i];
    }
}

static void bq_proc(LsmBq *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);
            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
    while (i < n) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }
    bq->z1 = z1; bq->z2 = z2;
}

static void cascade_proc(LsmBq *bqs, int nsec, float *a, float *b, size_t n) {
    float *src = a, *dst = b;
    for (int s = 0; s < nsec; s++) {
        bq_proc(&bqs[s], src, dst, n);
        float *t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, n * sizeof(float));
}

static inline float neon_rcp_nr1(float d) {
    float e = vrecpes_f32(d);
    e = e * vrecpss_f32(d, e);
    return e;
}
static inline float neon_rcp_nr2(float d) {
    float e = vrecpes_f32(d);
    e = e * vrecpss_f32(d, e);
    e = e * vrecpss_f32(d, e);
    return e;
}
static inline float neon_rcp_nr3(float d) {
    float e = vrecpes_f32(d);
    e = e * vrecpss_f32(d, e);
    e = e * vrecpss_f32(d, e);
    e = e * vrecpss_f32(d, e);
    return e;
}

typedef struct { float s1, s2; int hold; } AlcSt;

static inline float alc_step(AlcSt *st, float x, float a_att, float a_rel, int H, float th) {
    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    if (ax > s1) {
        s1 = s1 + a_att * (ax - s1);
        float a2 = (s1_old > s2) ? a_att : a_rel;
        s2 = s2 + a2 * (s1 - s2);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if (ax > th * s1) st->hold = H;
            else st->hold--;
        } else {
            s1 = s1 + a_rel * (ax - s1);
        }
        s2 = s2 + a_rel * (s1 - s2);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

/* u_mode:
 * 0: y / d,  g = ei / eo
 * 1: y * (1/d), g = ei * (1/eo)
 * 2: y * (1/d), g = ei / eo
 * 3: y / d,     g = ei * (1/eo)
 * 4: y * neon_rcp_nr2(d), g = ei * neon_rcp_nr2(eo)
 * 5: y * neon_rcp_nr2(d), g = ei / eo
 * 6: y * neon_rcp_nr3(d), g = ei * neon_rcp_nr3(eo)
 * 7: vDSP_vdiv(d, y), vDSP_vdiv(eo, ei)
 * 8: vDSP_vdiv(d, y), g = ei * (1/eo)
 * 9: (0.8f / d) * y (for NLD input!), g = ei * (1/eo)
 * 10: (0.8f * y) / d, g = ei * (1/eo)
 * 11: f64(y / d), g = f64(ei / eo)
 * 12: y * neon_rcp_nr1(d), g = ei * neon_rcp_nr1(eo)
 */
void run_udiv(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    float a_att, float a_rel, int H, float th, float init_val, float floor_val,
    int u_mode
) {
    LsmBq lp48[16], pre[16], post[16], ell[8];
    for (int i = 0; i < n_lp48; i++) bq_init(&lp48[i], lp48_c[5*i], lp48_c[5*i+1], lp48_c[5*i+2], lp48_c[5*i+3], lp48_c[5*i+4]);
    for (int i = 0; i < n_pre; i++)  bq_init(&pre[i],  pre_c[5*i],  pre_c[5*i+1],  pre_c[5*i+2],  pre_c[5*i+3],  pre_c[5*i+4]);
    for (int i = 0; i < n_post; i++) bq_init(&post[i], post_c[5*i], post_c[5*i+1], post_c[5*i+2], post_c[5*i+3], post_c[5*i+4]);
    for (int i = 0; i < n_ell; i++)  bq_init(&ell[i],  ell_c[5*i],  ell_c[5*i+1],  ell_c[5*i+2],  ell_c[5*i+3],  ell_c[5*i+4]);

    float *b48a = (float *)malloc(bs * sizeof(float));
    float *b48b = (float *)malloc(bs * sizeof(float));
    size_t max8 = bs / 6 + 4;
    float *b8a = (float *)malloc(max8 * sizeof(float));
    float *b8b = (float *)malloc(max8 * sizeof(float));
    float *ei_buf = (float *)malloc(max8 * sizeof(float));
    float *d_buf = (float *)malloc(max8 * sizeof(float));
    float *y_buf = (float *)malloc(max8 * sizeof(float));

    AlcSt st_in = {init_val, init_val, H};
    AlcSt st_out = {init_val, init_val, H};
    int phase = 0;
    float z_pre = 0.0f, z_post = 0.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t i = 0; i < m; i++)
            b48a[i] = 0.5f * (in_interleaved[2*(pos+i)] + in_interleaved[2*(pos+i)+1]);
        cascade_proc(lp48, n_lp48, b48a, b48b, m);

        int n8 = 0, ph0 = phase;
        for (size_t i = 0; i < m; i++) {
            if (phase == 0) b8a[n8++] = b48a[i];
            if (++phase == 6) phase = 0;
        }
        if (n8 > 0) {
            for (int k = 0; k < n8; k++) {
                float y = b8a[k];
                y_buf[k] = y;
                float ei = alc_step(&st_in, y, a_att, a_rel, H, th);
                ei_buf[k] = ei;
                d_buf[k] = (ei > floor_val) ? ei : floor_val;
            }
            if (u_mode == 7 || u_mode == 8) {
                vDSP_vdiv(d_buf, 1, y_buf, 1, b8a, 1, (vDSP_Length)n8);
                for (int k = 0; k < n8; k++) {
                    float u = b8a[k];
                    if (u > 1.2f) u = 1.2f; else if (u < -1.2f) u = -1.2f;
                    b8a[k] = 0.8f * u;
                }
            } else {
                for (int k = 0; k < n8; k++) {
                    float y = y_buf[k], d = d_buf[k], u;
                    if (u_mode == 0 || u_mode == 3) u = y / d;
                    else if (u_mode == 1 || u_mode == 2) u = y * (1.0f / d);
                    else if (u_mode == 4 || u_mode == 5) u = y * neon_rcp_nr2(d);
                    else if (u_mode == 6) u = y * neon_rcp_nr3(d);
                    else if (u_mode == 12) u = y * neon_rcp_nr1(d);
                    else if (u_mode == 11) u = (float)((double)y / (double)d);
                    else u = y / d;

                    if (u_mode == 9) {
                        float x = (0.8f / d) * y;
                        if (x > 0.96f) x = 0.96f; else if (x < -0.96f) x = -0.96f;
                        b8a[k] = x;
                    } else if (u_mode == 10) {
                        float x = (0.8f * y) / d;
                        if (x > 0.96f) x = 0.96f; else if (x < -0.96f) x = -0.96f;
                        b8a[k] = x;
                    } else {
                        if (u > 1.2f) u = 1.2f; else if (u < -1.2f) u = -1.2f;
                        b8a[k] = 0.8f * u;
                    }
                }
            }
            vvtanhf(b8a, b8a, &n8);
            for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            if (pre_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }

            for (int k = 0; k < n8; k++) {
                float sp = b8a[k];
                y_buf[k] = sp;
                float eo = alc_step(&st_out, sp, a_att, a_rel, H, th);
                d_buf[k] = (eo > floor_val) ? eo : floor_val;
            }
            if (u_mode == 7) {
                vDSP_vdiv(d_buf, 1, ei_buf, 1, b8b, 1, (vDSP_Length)n8);
                vDSP_vmul(y_buf, 1, b8b, 1, b8a, 1, (vDSP_Length)n8);
            } else {
                for (int k = 0; k < n8; k++) {
                    float sp = y_buf[k], ei = ei_buf[k], d = d_buf[k], g;
                    if (u_mode == 0 || u_mode == 2 || u_mode == 5) g = ei / d;
                    else if (u_mode == 4) g = ei * neon_rcp_nr2(d);
                    else if (u_mode == 6) g = ei * neon_rcp_nr3(d);
                    else if (u_mode == 12) g = ei * neon_rcp_nr1(d);
                    else if (u_mode == 11) g = (float)((double)ei / (double)d);
                    else g = ei * (1.0f / d);
                    b8a[k] = sp * g;
                }
            }
            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
        }
        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            b48a[i] = (ph == 0) ? (6.0f * b8a[idx8++]) : 0.0f;
            if (++ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }
    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf); free(d_buf); free(y_buf);
}
""")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-lm", "-o", str(DYLIB)], check=True)
lib_ud = ctypes.CDLL(str(DYLIB))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_ud.run_udiv.argtypes = [
    _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t,
    _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int, _f32p, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int,
]


def flat_f32(secs):
    a = array.array("f")
    for s in secs: a.extend(s)
    return a


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    def make_sine(amp):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        return s

    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_mus = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    sigs = [("0.299", make_sine(0.299)), ("0.300", make_sine(0.300)), ("0.301", make_sine(0.301)), ("bass ", x_bas), ("mus  ", x_mus)]
    oos = {}
    for nm, s in sigs:
        oos[nm] = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
        ]), 2)[0]

    names = [
        "0: y/d,       ei/eo     ",
        "1: y*(1/d),   ei*(1/eo) ",
        "2: y*(1/d),   ei/eo     ",
        "3: y/d,       ei*(1/eo) ",
        "4: nr2(d),    nr2(eo)   ",
        "5: nr2(d),    ei/eo     ",
        "6: nr3(d),    nr3(eo)   ",
        "7: vDSP_vdiv, vDSP_vdiv ",
        "8: vDSP_vdiv, ei*(1/eo) ",
        "9: (0.8/d)*y, ei*(1/eo) ",
        "10:(0.8*y)/d, ei*(1/eo) ",
        "11:f64 div,   f64 div   ",
        "12:nr1(d),    nr1(eo)   ",
    ]
    print("=== Sweep ALL 13 division/reciprocal modes on 0.299, 0.300, 0.301, bass_sines, music_synth (bs=48) ===")
    for um in range(13):
        res = []
        for nm, s in sigs:
            n_fr = len(s) // 2
            out = array.array("f", [0.0]) * n_fr
            lib_ud.run_udiv(
                (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * n_fr).from_buffer(out), n_fr, 48,
                (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
                (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
                (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
                (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
                1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, um,
            )
            oo = oos[nm]
            sl = slice(28800, None) if nm.startswith("0.") else slice(None)
            res.append(f"{nm}:{oracle.compare_f32(oo[sl], out[sl])['snr_db']:6.2f}")
        print(f"  {names[um]} | " + " | ".join(res))


if __name__ == "__main__":
    main()
