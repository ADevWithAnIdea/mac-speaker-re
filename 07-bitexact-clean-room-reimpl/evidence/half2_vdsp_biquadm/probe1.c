#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    if (ua == ub) return 0;
    int32_t sa = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int64_t d = (int64_t)sa - (int64_t)sb;
    if (d < 0) d = -d;
    return (d > 1000000) ? 1000000 : (int)d;
}

static void run_vdsp(const double *coeffs, size_t n_sec, size_t n_ch,
                     float **in_ch, float **out_ch, size_t n_frames, size_t bs,
                     vDSP_Stride ix, vDSP_Stride iy) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, n_sec, n_ch);
    const float *ins[16];
    float *outs[16];
    for (size_t off = 0; off < n_frames; off += bs) {
        size_t m = (off + bs <= n_frames) ? bs : (n_frames - off);
        for (size_t c = 0; c < n_ch; c++) {
            ins[c] = in_ch[c] + off * (size_t)ix;
            outs[c] = out_ch[c] + off * (size_t)iy;
        }
        vDSP_biquadm(setup, ins, ix, outs, iy, m);
    }
    vDSP_biquadm_DestroySetup(setup);
}

/* Generate deterministic pseudo-random audio */
static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

/* Resonant biquad coefficients (high-Q peaking / Butterworth-like) */
static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch) {
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            double f0 = 80.0 + 37.3 * (double)s + 19.7 * (double)c;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 4.0 + 0.7 * (double)s + 0.3 * (double)c;
            double A = 1.4142135623730951 + 0.05 * (double)s - 0.03 * (double)c;
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double b0 = (1.0 + alpha * A) / a0;
            double b1 = (-2.0 * cos(w0)) / a0;
            double b2 = (1.0 - alpha * A) / a0;
            double a1 = (-2.0 * cos(w0)) / a0;
            double a2 = (1.0 - alpha / A) / a0;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = a1; dst[4] = a2;
        }
    }
}

/* Candidate 1-section single-channel kernels */
typedef enum {
    K_TDF2_NOFMA = 0,
    K_TDF2_FMA_A,     /* y=fma(b0,x,s1); s1=fma(-a1,y,fma(b1,x,s2)); s2=fma(-a2,y,b2*x) */
    K_TDF2_FMA_B,     /* y=fma(b0,x,s1); s1=fma(b1,x,fma(-a1,y,s2)); s2=fma(b2,x,-a2*y) */
    K_TDF2_FMA_C,     /* y=fma(b0,x,s1); s1=fma(b1,x,s2)-a1*y ... actually fma(-a1,y,s2)+b1*x */
    K_TDF2_FMA_D,     /* y=fma(b0,x,s1); s1=fma(-a1,y,s2)+b1*x; s2=b2*x-a2*y */
    K_TDF2_FMA_E,     /* y=fma(b0,x,s1); s1=fma(-a1,y,b1*x)+s2; s2=fma(-a2,y,b2*x) */
    K_TDF2_FMA_F,     /* y=fma(b0,x,s1); s1=fma(b1,x,-a1*y)+s2; s2=fma(b2,x,-a2*y) */
    K_TDF2_FMA_G,     /* y=fma(b0,x,s1); s1=s2+fma(-a1,y,b1*x); s2=fma(-a2,y,b2*x) (same as E) */
    K_DF2_NOFMA,
    K_DF2_FMA_A,      /* w = x - a1*z1 - a2*z2; y = b0*w + b1*z1 + b2*z2 */
    K_DF2_FMA_B,      /* w = fma(-a2,z2,fma(-a1,z1,x)); y = fma(b2,z2,fma(b1,z1,b0*w)) */
    K_DF2_FMA_C,      /* w = fma(-a1,z1,fma(-a2,z2,x)); y = fma(b1,z1,fma(b2,z2,b0*w)) */
    K_DF2_FMA_D,      /* w = fma(-a2,z2,x) - a1*z1; y = fma(b0,w,fma(b1,z1,b2*z2)) */
    K_DF2_FMA_E,      /* w = x + fma(-a1,z1,-a2*z2); y = fma(b0,w,fma(b1,z1,b2*z2)) */
    K_DF2_FMA_F,      /* w = fma(-a1,z1,x - a2*z2); y = fma(b0,w,fma(b2,z2,b1*z1)) */
    K_DF1_NOFMA,
    K_DF1_FMA_A,      /* y = fma(-a2,y2,fma(-a1,y1,fma(b2,x2,fma(b1,x1,b0*x)))) */
    K_DF1_FMA_B,      /* y = fma(b0,x,fma(b1,x1,fma(b2,x2,fma(-a1,y1,-a2*y2)))) */
    K_DF1_FMA_C,      /* y = fma(b0,x,fma(b1,x1,b2*x2)) + fma(-a1,y1,-a2*y2) */
    K_DF1_FMA_D,      /* y = fma(b0,x,fma(b1,x1,b2*x2)) - fma(a1,y1,a2*y2) */
    K_DF1_FMA_E,      /* y = fma(-a2,y2,fma(b2,x2,fma(-a1,y1,fma(b1,x1,b0*x)))) */
    K_DF1_FMA_F,      /* y = fma(b0,x,fma(-a1,y1,fma(b1,x1,fma(-a2,y2,b2*x2)))) */
    K_DF1_FMA_G,      /* y = fma(b0,x,fma(b1,x1,fma(-a1,y1,fma(b2,x2,-a2*y2)))) */
    K_DF1_FMA_H,      /* y = fma(-a1,y1,fma(-a2,y2,fma(b0,x,fma(b1,x1,b2*x2)))) */
    K_DF2_F64,
    K_TDF2_F64,
    K_DF1_F64,
    K_COUNT
} KernelKind;

static const char *knames[] = {
    "TDF2_NOFMA", "TDF2_FMA_A", "TDF2_FMA_B", "TDF2_FMA_C", "TDF2_FMA_D",
    "TDF2_FMA_E", "TDF2_FMA_F", "TDF2_FMA_G",
    "DF2_NOFMA", "DF2_FMA_A", "DF2_FMA_B", "DF2_FMA_C", "DF2_FMA_D", "DF2_FMA_E", "DF2_FMA_F",
    "DF1_NOFMA", "DF1_FMA_A", "DF1_FMA_B", "DF1_FMA_C", "DF1_FMA_D", "DF1_FMA_E", "DF1_FMA_F", "DF1_FMA_G", "DF1_FMA_H",
    "DF2_F64", "TDF2_F64", "DF1_F64"
};

static void run_candidate(KernelKind k, const double *c5, const float *in, float *out, size_t n) {
    float b0 = (float)c5[0], b1 = (float)c5[1], b2 = (float)c5[2];
    float a1 = (float)c5[3], a2 = (float)c5[4];
    float s1 = 0.0f, s2 = 0.0f, x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
    double ds1 = 0.0, ds2 = 0.0, dx1 = 0.0, dx2 = 0.0, dy1 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        float x = in[i], y = 0.0f, w = 0.0f;
        switch (k) {
            case K_TDF2_NOFMA:
                y = b0 * x + s1;
                s1 = b1 * x - a1 * y + s2;
                s2 = b2 * x - a2 * y;
                break;
            case K_TDF2_FMA_A:
                y = fmaf(b0, x, s1);
                s1 = fmaf(-a1, y, fmaf(b1, x, s2));
                s2 = fmaf(-a2, y, b2 * x);
                break;
            case K_TDF2_FMA_B:
                y = fmaf(b0, x, s1);
                s1 = fmaf(b1, x, fmaf(-a1, y, s2));
                s2 = fmaf(b2, x, -a2 * y);
                break;
            case K_TDF2_FMA_C:
                y = fmaf(b0, x, s1);
                s1 = fmaf(b1, x, s2) - a1 * y;
                s2 = b2 * x - a2 * y;
                break;
            case K_TDF2_FMA_D:
                y = fmaf(b0, x, s1);
                s1 = fmaf(-a1, y, s2) + b1 * x;
                s2 = b2 * x - a2 * y;
                break;
            case K_TDF2_FMA_E:
                y = fmaf(b0, x, s1);
                s1 = fmaf(-a1, y, b1 * x) + s2;
                s2 = fmaf(-a2, y, b2 * x);
                break;
            case K_TDF2_FMA_F:
                y = fmaf(b0, x, s1);
                s1 = fmaf(b1, x, -a1 * y) + s2;
                s2 = fmaf(b2, x, -a2 * y);
                break;
            case K_TDF2_FMA_G:
                y = b0 * x + s1;
                s1 = fmaf(-a1, y, fmaf(b1, x, s2));
                s2 = fmaf(-a2, y, b2 * x);
                break;
            case K_DF2_NOFMA:
                w = x - a1 * s1 - a2 * s2;
                y = b0 * w + b1 * s1 + b2 * s2;
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_A:
                w = x - fmaf(a1, s1, a2 * s2);
                y = fmaf(b0, w, fmaf(b1, s1, b2 * s2));
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_B:
                w = fmaf(-a2, s2, fmaf(-a1, s1, x));
                y = fmaf(b2, s2, fmaf(b1, s1, b0 * w));
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_C:
                w = fmaf(-a1, s1, fmaf(-a2, s2, x));
                y = fmaf(b1, s1, fmaf(b2, s2, b0 * w));
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_D:
                w = fmaf(-a1, s1, x) - a2 * s2;
                y = fmaf(b0, w, fmaf(b1, s1, b2 * s2));
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_E:
                w = x + fmaf(-a1, s1, -a2 * s2);
                y = fmaf(b0, w, fmaf(b1, s1, b2 * s2));
                s2 = s1; s1 = w;
                break;
            case K_DF2_FMA_F:
                w = fmaf(-a1, s1, fmaf(-a2, s2, x));
                y = fmaf(b0, w, fmaf(b1, s1, b2 * s2));
                s2 = s1; s1 = w;
                break;
            case K_DF1_NOFMA:
                y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_A:
                y = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * x))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_B:
                y = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2 * y2))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_C:
                y = fmaf(b0, x, fmaf(b1, x1, b2 * x2)) + fmaf(-a1, y1, -a2 * y2);
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_D:
                y = fmaf(b0, x, fmaf(b1, x1, b2 * x2)) - fmaf(a1, y1, a2 * y2);
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_E:
                y = fmaf(-a2, y2, fmaf(b2, x2, fmaf(-a1, y1, fmaf(b1, x1, b0 * x))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_F:
                y = fmaf(b0, x, fmaf(-a1, y1, fmaf(b1, x1, fmaf(-a2, y2, b2 * x2))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_G:
                y = fmaf(b0, x, fmaf(b1, x1, fmaf(-a1, y1, fmaf(b2, x2, -a2 * y2))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF1_FMA_H:
                y = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b0, x, fmaf(b1, x1, b2 * x2))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
                break;
            case K_DF2_F64: {
                double dw = (double)x - (double)a1 * ds1 - (double)a2 * ds2;
                double dy = (double)b0 * dw + (double)b1 * ds1 + (double)b2 * ds2;
                ds2 = ds1; ds1 = dw;
                y = (float)dy;
                break;
            }
            case K_TDF2_F64: {
                double dy = (double)b0 * (double)x + ds1;
                ds1 = (double)b1 * (double)x - (double)a1 * dy + ds2;
                ds2 = (double)b2 * (double)x - (double)a2 * dy;
                y = (float)dy;
                break;
            }
            case K_DF1_F64: {
                double dy = (double)b0 * (double)x + (double)b1 * dx1 + (double)b2 * dx2 - (double)a1 * dy1 - (double)a2 * dy2;
                dx2 = dx1; dx1 = (double)x; dy2 = dy1; dy1 = dy;
                y = (float)dy;
                break;
            }
            default: break;
        }
        out[i] = y;
    }
}

int main(void) {
    const size_t N = 512;
    float in_buf[16][512], ref_buf[16][512], test_buf[16][512];
    float *in_ptrs[16], *ref_ptrs[16], *test_ptrs[16];
    for (size_t c = 0; c < 16; c++) {
        gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));
        in_ptrs[c] = in_buf[c];
        ref_ptrs[c] = ref_buf[c];
        test_ptrs[c] = test_buf[c];
    }

    printf("=== 1. Block-size invariance sweep (S=1, C=1..8) ===\n");
    size_t bss[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 64, 512};
    size_t n_bss = sizeof(bss) / sizeof(bss[0]);
    for (size_t C = 1; C <= 8; C++) {
        double coeffs[8 * 5];
        fill_coeffs(coeffs, 1, C);
        run_vdsp(coeffs, 1, C, in_ptrs, ref_ptrs, N, 512, 1, 1);
        printf("C=%zu:", C);
        for (size_t bi = 0; bi < n_bss; bi++) {
            run_vdsp(coeffs, 1, C, in_ptrs, test_ptrs, N, bss[bi], 1, 1);
            int diffs = 0, max_u = 0;
            for (size_t c = 0; c < C; c++) {
                for (size_t i = 0; i < N; i++) {
                    if (f2u(ref_buf[c][i]) != f2u(test_buf[c][i])) {
                        diffs++;
                        int u = ulp_diff(ref_buf[c][i], test_buf[c][i]);
                        if (u > max_u) max_u = u;
                    }
                }
            }
            if (diffs > 0) printf(" bs=%zu(%d/%du)", bss[bi], diffs, max_u);
            else printf(" bs=%zu(OK)", bss[bi]);
        }
        printf("\n");
    }

    printf("\n=== 2. Cross-channel identity test (S=1, identical coeffs+input on ch0 across C=1..8) ===\n");
    double c1[5];
    fill_coeffs(c1, 1, 1);
    float ref_c1_512[512], ref_c1_1[512];
    {
        float *p_in[1] = {in_buf[0]}, *p_out[1] = {ref_c1_512};
        run_vdsp(c1, 1, 1, p_in, p_out, N, 512, 1, 1);
        p_out[0] = ref_c1_1;
        run_vdsp(c1, 1, 1, p_in, p_out, N, 1, 1, 1);
    }
    for (size_t C = 1; C <= 8; C++) {
        double coeffs[8 * 5];
        for (size_t c = 0; c < C; c++) memcpy(coeffs + c * 5, c1, 5 * sizeof(double));
        float *p_in[8];
        for (size_t c = 0; c < C; c++) p_in[c] = in_buf[0];

        run_vdsp(coeffs, 1, C, p_in, test_ptrs, N, 512, 1, 1);
        int d512_vs_c1_512 = 0, d512_vs_c1_1 = 0, ch_mismatch_512 = 0;
        for (size_t i = 0; i < N; i++) {
            if (f2u(test_buf[0][i]) != f2u(ref_c1_512[i])) d512_vs_c1_512++;
            if (f2u(test_buf[0][i]) != f2u(ref_c1_1[i])) d512_vs_c1_1++;
            for (size_t c = 1; c < C; c++)
                if (f2u(test_buf[c][i]) != f2u(test_buf[0][i])) ch_mismatch_512++;
        }

        run_vdsp(coeffs, 1, C, p_in, test_ptrs, N, 1, 1, 1);
        int d1_vs_c1_512 = 0, d1_vs_c1_1 = 0, ch_mismatch_1 = 0;
        for (size_t i = 0; i < N; i++) {
            if (f2u(test_buf[0][i]) != f2u(ref_c1_512[i])) d1_vs_c1_512++;
            if (f2u(test_buf[0][i]) != f2u(ref_c1_1[i])) d1_vs_c1_1++;
            for (size_t c = 1; c < C; c++)
                if (f2u(test_buf[c][i]) != f2u(test_buf[0][i])) ch_mismatch_1++;
        }
        printf("C=%zu: bs512(vs C1_512=%d, vs C1_1=%d, ch_mis=%d) | bs1(vs C1_512=%d, vs C1_1=%d, ch_mis=%d)\n",
               C, d512_vs_c1_512, d512_vs_c1_1, ch_mismatch_512,
               d1_vs_c1_512, d1_vs_c1_1, ch_mismatch_1);
    }

    printf("\n=== 3. Candidate kernels vs S=1 on C=1,2,4 (bs=512 and bs=1) ===\n");
    size_t test_cs[] = {1, 2, 3, 4, 5, 8};
    for (size_t ci = 0; ci < 6; ci++) {
        size_t C = test_cs[ci];
        double coeffs[8 * 5];
        for (size_t c = 0; c < C; c++) memcpy(coeffs + c * 5, c1, 5 * sizeof(double));
        float *p_in[8];
        for (size_t c = 0; c < C; c++) p_in[c] = in_buf[0];

        size_t btest[2] = {512, 1};
        for (int bi = 0; bi < 2; bi++) {
            run_vdsp(coeffs, 1, C, p_in, ref_ptrs, N, btest[bi], 1, 1);
            printf("C=%zu bs=%zu (ch0): ", C, btest[bi]);
            int found = 0;
            int best_d = 999999, best_u = 999999;
            int best_k = -1;
            for (int k = 0; k < K_COUNT; k++) {
                float cand[512];
                run_candidate((KernelKind)k, c1, in_buf[0], cand, N);
                int d = 0, mu = 0;
                for (size_t i = 0; i < N; i++) {
                    if (f2u(cand[i]) != f2u(ref_buf[0][i])) {
                        d++;
                        int u = ulp_diff(cand[i], ref_buf[0][i]);
                        if (u > mu) mu = u;
                    }
                }
                if (d == 0) {
                    printf("EXACT=%s ", knames[k]);
                    found = 1;
                }
                if (d < best_d || (d == best_d && mu < best_u)) {
                    best_d = d; best_u = mu; best_k = k;
                }
            }
            if (!found) {
                printf("NO EXACT (best=%s: %d diffs, max %d ulp)", knames[best_k], best_d, best_u);
            }
            printf("\n");
        }
    }

    return 0;
}
