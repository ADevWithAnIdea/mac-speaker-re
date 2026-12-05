#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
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

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch, uint32_t seed) {
    uint32_t st = seed;
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            st = st * 1664525u + 1013904223u;
            double r1 = (double)(st & 0xffffu) / 65536.0;
            st = st * 1664525u + 1013904223u;
            double r2 = (double)(st & 0xffffu) / 65536.0;
            double f0 = 40.0 + 4000.0 * r1 * r1;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 0.7 + 12.0 * r2;
            double A = 0.5 + 1.5 * ((double)((s + c) % 7) / 6.0);
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = (1.0 + alpha * A) / a0;
            dst[1] = (-2.0 * cos(w0)) / a0;
            dst[2] = (1.0 - alpha * A) / a0;
            dst[3] = (-2.0 * cos(w0)) / a0;
            dst[4] = (1.0 - alpha / A) / a0;
        }
    }
}

/* Candidate full clean-room model */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} SecState;

typedef struct {
    size_t n_sec;
    size_t n_ch;
    SecState *secs; /* [s * n_ch + c] */
} ModelSetup;

static void sec_set_double(SecState *st, double b0d, double b1d, double b2d, double a1d, double a2d) {
    st->b0 = (float)b0d;
    st->b1 = (float)b1d;
    st->b2 = (float)b2d;
    st->a1 = (float)a1d;
    st->a2 = (float)a2d;

    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = b0d * xi + z1d;
        z1d = b1d * xi - a1d * out + z2d;
        z2d = b2d * xi - a2d * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -a1d;
    C2d[0] = 0.0; C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -a1d * C1d[i - 1] - a2d * C1d[i - 2];
        C2d[i] = -a1d * C2d[i - 1] - a2d * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        st->H[i] = (float)hd[i];
        st->C1[i] = (float)C1d[i];
        st->C2[i] = (float)C2d[i];
    }
}

static ModelSetup *model_create(const double *coeffs, size_t n_sec, size_t n_ch) {
    ModelSetup *m = (ModelSetup *)calloc(1, sizeof(ModelSetup));
    m->n_sec = n_sec;
    m->n_ch = n_ch;
    m->secs = (SecState *)calloc(n_sec * n_ch, sizeof(SecState));
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            const double *p = coeffs + (s * n_ch + c) * 5;
            sec_set_double(&m->secs[s * n_ch + c], p[0], p[1], p[2], p[3], p[4]);
        }
    }
    return m;
}

static void model_destroy(ModelSetup *m) {
    if (!m) return;
    free(m->secs);
    free(m);
}

static void model_process_single_ch_tier3(SecState *st, const float *x, vDSP_Stride ix,
                                          float *y, vDSP_Stride iy, size_t n) {
    const float b0 = st->b0, b1 = st->b1, b2 = st->b2, a1 = st->a1, a2 = st->a2;
    const float *H = st->H, *C1 = st->C1, *C2 = st->C2;
    float z1 = st->z1, z2 = st->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        float xb[8], yb[8];
        for (int k = 0; k < 8; k++) xb[k] = x[(i + (size_t)k) * (size_t)ix];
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
        for (int k = 0; k < 8; k++) y[(i + (size_t)k) * (size_t)iy] = yb[k];
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        float xb[4], yb[4];
        for (int k = 0; k < 4; k++) xb[k] = x[(i + (size_t)k) * (size_t)ix];
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 0; k < 4; k++) y[(i + (size_t)k) * (size_t)iy] = yb[k];
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
    for (; i < n; i++) {
        float xi = x[i * (size_t)ix];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * yi);
        y[i * (size_t)iy] = yi;
    }
    st->z1 = z1; st->z2 = z2;
}

static void model_process(ModelSetup *m, const float *const *X, vDSP_Stride IX,
                          float *const *Y, vDSP_Stride IY, size_t N) {
    if (N == 0) return;
    size_t C = m->n_ch;
    size_t S = m->n_sec;

    /* Paired/quad channels: 0 .. (C & ~1) - 1 */
    size_t n_paired = C & ~(size_t)1;
    if (N == 1) {
        for (size_t c = 0; c < C; c++) {
            float x = X[c][0];
            for (size_t s = 0; s < S; s++) {
                SecState *st = &m->secs[s * C + c];
                float y = fmaf(st->b0, x, st->z1);
                st->z1 = fmaf(-st->a1, y, fmaf(st->b1, x, st->z2));
                st->z2 = fmaf(st->b2, x, -st->a2 * y);
                x = y;
            }
            Y[c][0] = x;
        }
        return;
    }

    for (size_t c = 0; c < n_paired; c++) {
        for (size_t i = 0; i < N; i++) {
            float x = X[c][i * (size_t)IX];
            for (size_t s = 0; s < S; s++) {
                SecState *st = &m->secs[s * C + c];
                float y = fmaf(st->b0, x, st->z1);
                st->z1 = fmaf(-st->a1, y, fmaf(st->b1, x, st->z2));
                st->z2 = fmaf(-st->a2, y, st->b2 * x);
                x = y;
            }
            Y[c][i * (size_t)IY] = x;
        }
    }

    if (C & 1) {
        size_t c = C - 1;
        /* Section by section */
        for (size_t s = 0; s < S; s++) {
            const float *src = (s == 0) ? X[c] : Y[c];
            vDSP_Stride src_str = (s == 0) ? IX : IY;
            model_process_single_ch_tier3(&m->secs[s * C + c], src, src_str, Y[c], IY, N);
        }
    }
}

int main(void) {
    const size_t N = 512;
    float in_buf[16][512], ref_buf[16][512], my_buf[16][512];
    const float *in_ptrs[16];
    float *ref_ptrs[16], *my_ptrs[16];
    for (size_t c = 0; c < 16; c++) {
        gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));
        in_ptrs[c] = in_buf[c];
        ref_ptrs[c] = ref_buf[c];
        my_ptrs[c] = my_buf[c];
    }

    double coeffs[32 * 16 * 5];

    printf("=== 1. Full sweep C=1..9 x S={1,2,3,4,8,23} x bs={1..17,64,256,512} ===\n");
    size_t secs[] = {1, 2, 3, 4, 8, 23};
    size_t bss[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 64, 256, 512};
    size_t n_bss = sizeof(bss) / sizeof(bss[0]);
    int total_cases = 0, total_pass = 0;
    for (size_t C = 1; C <= 9; C++) {
        for (size_t si = 0; si < 6; si++) {
            size_t S = secs[si];
            fill_coeffs(coeffs, S, C, (uint32_t)(C * 1000 + S));
            int sec_fails = 0;
            for (size_t bi = 0; bi < n_bss; bi++) {
                size_t bs = bss[bi];
                total_cases++;
                vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, S, C);
                ModelSetup *ms = model_create(coeffs, S, C);
                for (size_t off = 0; off < N; off += bs) {
                    size_t m = (off + bs <= N) ? bs : (N - off);
                    const float *ins[16];
                    float *ro[16], *mo[16];
                    for (size_t c = 0; c < C; c++) {
                        ins[c] = in_buf[c] + off;
                        ro[c] = ref_buf[c] + off;
                        mo[c] = my_buf[c] + off;
                    }
                    vDSP_biquadm(vs, ins, 1, ro, 1, m);
                    model_process(ms, ins, 1, mo, 1, m);
                }
                vDSP_biquadm_DestroySetup(vs);
                model_destroy(ms);
                int d = 0;
                for (size_t c = 0; c < C; c++)
                    for (size_t i = 0; i < N; i++)
                        if (f2u(ref_buf[c][i]) != f2u(my_buf[c][i])) d++;
                if (d == 0) {
                    total_pass++;
                } else {
                    sec_fails++;
                    if (sec_fails <= 5) {
                        printf("  FAIL C=%zu S=%zu bs=%zu: %d diffs\n", C, S, bs, d);
                    }
                }
            }
        }
    }
    printf("Sweep result: %d / %d PASS\n", total_pass, total_cases);

    printf("\n=== 2. Random variable chunk sizes per call (C=1..8, S=8) ===\n");
    size_t rand_chunks[] = {1, 7, 4, 3, 9, 2, 13, 8, 5, 1, 16, 6, 11, 2, 1, 31, 4, 15, 2, 3, 19, 1};
    size_t n_rc = sizeof(rand_chunks) / sizeof(rand_chunks[0]);
    for (size_t C = 1; C <= 8; C++) {
        size_t S = 8;
        fill_coeffs(coeffs, S, C, (uint32_t)(777 + C));
        vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, S, C);
        ModelSetup *ms = model_create(coeffs, S, C);
        size_t off = 0;
        for (size_t k = 0; off < N; k++) {
            size_t bs = rand_chunks[k % n_rc];
            size_t m = (off + bs <= N) ? bs : (N - off);
            const float *ins[16];
            float *ro[16], *mo[16];
            for (size_t c = 0; c < C; c++) {
                ins[c] = in_buf[c] + off;
                ro[c] = ref_buf[c] + off;
                mo[c] = my_buf[c] + off;
            }
            vDSP_biquadm(vs, ins, 1, ro, 1, m);
            model_process(ms, ins, 1, mo, 1, m);
            off += m;
        }
        vDSP_biquadm_DestroySetup(vs);
        model_destroy(ms);
        int d = 0;
        for (size_t c = 0; c < C; c++)
            for (size_t i = 0; i < N; i++)
                if (f2u(ref_buf[c][i]) != f2u(my_buf[c][i])) d++;
        printf("  C=%zu rand_chunks: %d diffs\n", C, d);
    }

    printf("\n=== 3. Non-unit strides IX, IY in {1, 2, 3, 4} for C=1, 2, 3, 4 (S=4, bs=1, 3, 4, 7, 8, 512) ===\n");
    float str_in[16][512 * 4], str_ref[16][512 * 4], str_my[16][512 * 4];
    for (size_t c = 0; c < 4; c++) {
        for (size_t i = 0; i < N; i++) {
            for (int k = 0; k < 4; k++) str_in[c][i * 4 + k] = in_buf[c][i];
        }
    }
    int str_pass = 0, str_total = 0;
    size_t str_bss[] = {1, 3, 4, 7, 8, 512};
    for (size_t C = 1; C <= 4; C++) {
        fill_coeffs(coeffs, 4, C, (uint32_t)(999 + C));
        for (vDSP_Stride ix = 1; ix <= 4; ix++) {
            for (vDSP_Stride iy = 1; iy <= 4; iy++) {
                for (size_t bi = 0; bi < 6; bi++) {
                    size_t bs = str_bss[bi];
                    str_total++;
                    vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 4, C);
                    ModelSetup *ms = model_create(coeffs, 4, C);
                    for (size_t off = 0; off < N; off += bs) {
                        size_t m = (off + bs <= N) ? bs : (N - off);
                        const float *ins[4];
                        float *ro[4], *mo[4];
                        for (size_t c = 0; c < C; c++) {
                            ins[c] = str_in[c] + off * (size_t)ix;
                            ro[c] = str_ref[c] + off * (size_t)iy;
                            mo[c] = str_my[c] + off * (size_t)iy;
                        }
                        vDSP_biquadm(vs, ins, ix, ro, iy, m);
                        model_process(ms, ins, ix, mo, iy, m);
                    }
                    vDSP_biquadm_DestroySetup(vs);
                    model_destroy(ms);
                    int d = 0;
                    for (size_t c = 0; c < C; c++)
                        for (size_t i = 0; i < N; i++)
                            if (f2u(str_ref[c][i * (size_t)iy]) != f2u(str_my[c][i * (size_t)iy])) d++;
                    if (d == 0) str_pass++;
                    else printf("  STRIDE FAIL C=%zu ix=%ld iy=%ld bs=%zu: %d diffs\n", C, ix, iy, bs, d);
                }
            }
        }
    }
    printf("Stride test: %d / %d PASS\n", str_pass, str_total);

    return 0;
}
