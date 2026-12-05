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

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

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
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = (1.0 + alpha * A) / a0;
            dst[1] = (-2.0 * cos(w0)) / a0;
            dst[2] = (1.0 - alpha * A) / a0;
            dst[3] = (-2.0 * cos(w0)) / a0;
            dst[4] = (1.0 - alpha / A) / a0;
        }
    }
}

static void run_tdf2(const double *coeffs, size_t n_sec, size_t n_ch,
                     float **in_ch, float **out_ch, size_t n, int s2_v1) {
    float s1[32][16] = {{0}}, s2[32][16] = {{0}};
    for (size_t c = 0; c < n_ch; c++) {
        for (size_t i = 0; i < n; i++) {
            float x = in_ch[c][i];
            for (size_t s = 0; s < n_sec; s++) {
                const double *p = coeffs + (s * n_ch + c) * 5;
                float b0 = (float)p[0], b1 = (float)p[1], b2 = (float)p[2];
                float a1 = (float)p[3], a2 = (float)p[4];
                float y = fmaf(b0, x, s1[s][c]);
                s1[s][c] = fmaf(-a1, y, fmaf(b1, x, s2[s][c]));
                s2[s][c] = s2_v1 ? fmaf(b2, x, -a2 * y) : fmaf(-a2, y, b2 * x);
                x = y;
            }
            out_ch[c][i] = x;
        }
    }
}

int main(void) {
    const size_t N = 512;
    float in_buf[4][512], out_s2v0[4][512], out_s2v1[4][512];
    float *in_ptrs[4], *v0_ptrs[4], *v1_ptrs[4];
    for (size_t c = 0; c < 4; c++) {
        gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));
        in_ptrs[c] = in_buf[c];
        v0_ptrs[c] = out_s2v0[c];
        v1_ptrs[c] = out_s2v1[c];
    }

    double coeffs[8 * 4 * 5];
    for (size_t C = 1; C <= 4; C++) {
        fill_coeffs(coeffs, 4, C);
        run_tdf2(coeffs, 4, C, in_ptrs, v0_ptrs, N, 0);
        run_tdf2(coeffs, 4, C, in_ptrs, v1_ptrs, N, 1);

        /* Prepare separate strided buffers where sample i is at i * stride */
        float sep_in[4][512 * 4], sep_out[4][512 * 4];
        /* Prepare interleaved buffer where sample i, ch c is at i * C + c */
        float ilv_in[512 * 4], ilv_out[512 * 4];

        vDSP_Stride strides[4] = {1, 2, 3, 4};
        for (int si = 0; si < 4; si++) {
            vDSP_Stride ix = strides[si];
            for (int sj = 0; sj < 4; sj++) {
                vDSP_Stride iy = strides[sj];
                memset(sep_in, 0, sizeof(sep_in));
                memset(sep_out, 0, sizeof(sep_out));
                for (size_t c = 0; c < C; c++)
                    for (size_t i = 0; i < N; i++)
                        sep_in[c][i * (size_t)ix] = in_buf[c][i];
                vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, C);
                const float *ins[4] = {sep_in[0], sep_in[1], sep_in[2], sep_in[3]};
                float *outs[4] = {sep_out[0], sep_out[1], sep_out[2], sep_out[3]};
                vDSP_biquadm(st, ins, ix, outs, iy, N);
                vDSP_biquadm_DestroySetup(st);

                int d0 = 0, d1 = 0;
                for (size_t c = 0; c < C; c++) {
                    for (size_t i = 0; i < N; i++) {
                        float y = sep_out[c][i * (size_t)iy];
                        if (f2u(y) != f2u(out_s2v0[c][i])) d0++;
                        if (f2u(y) != f2u(out_s2v1[c][i])) d1++;
                    }
                }
                if (ix == 1 && iy == 1)
                    printf("C=%zu SEP ix=%ld iy=%ld: vs_v0=%d vs_v1=%d\n", C, ix, iy, d0, d1);
                else if (d0 == 0 || d1 == 0)
                    printf("C=%zu SEP ix=%ld iy=%ld: vs_v0=%d vs_v1=%d\n", C, ix, iy, d0, d1);
                else
                    printf("C=%zu SEP ix=%ld iy=%ld: NEITHER (vs_v0=%d vs_v1=%d)\n", C, ix, iy, d0, d1);
            }
        }

        /* Also test interleaved ix=C, iy=C */
        if (C >= 2) {
            for (size_t c = 0; c < C; c++)
                for (size_t i = 0; i < N; i++)
                    ilv_in[i * C + c] = in_buf[c][i];
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, C);
            const float *ins[4];
            float *outs[4];
            for (size_t c = 0; c < C; c++) { ins[c] = ilv_in + c; outs[c] = ilv_out + c; }
            vDSP_biquadm(st, ins, (vDSP_Stride)C, outs, (vDSP_Stride)C, N);
            vDSP_biquadm_DestroySetup(st);
            int d0 = 0, d1 = 0;
            for (size_t c = 0; c < C; c++) {
                for (size_t i = 0; i < N; i++) {
                    float y = ilv_out[i * C + c];
                    if (f2u(y) != f2u(out_s2v0[c][i])) d0++;
                    if (f2u(y) != f2u(out_s2v1[c][i])) d1++;
                }
            }
            printf("C=%zu ILV ix=%zu iy=%zu: vs_v0=%d vs_v1=%d\n", C, C, C, d0, d1);
        }
    }
    return 0;
}
