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

/* TDF2 with s2 = fmaf(b2, x, -a2 * y) */
static void run_tdf2_bs1(const double *coeffs, size_t n_sec, size_t n_ch,
                         float **in_ch, float **out_ch, size_t n_frames) {
    float s1[32][16] = {{0}}, s2[32][16] = {{0}};
    for (size_t c = 0; c < n_ch; c++) {
        for (size_t i = 0; i < n_frames; i++) {
            float x = in_ch[c][i];
            for (size_t s = 0; s < n_sec; s++) {
                const double *p = coeffs + (s * n_ch + c) * 5;
                float b0 = (float)p[0], b1 = (float)p[1], b2 = (float)p[2];
                float a1 = (float)p[3], a2 = (float)p[4];
                float y = fmaf(b0, x, s1[s][c]);
                s1[s][c] = fmaf(-a1, y, fmaf(b1, x, s2[s][c]));
                s2[s][c] = fmaf(b2, x, -a2 * y);
                x = y;
            }
            out_ch[c][i] = x;
        }
    }
}

/* Test VbBiquad-style 3-tier TDF2 kernel on 1 channel, 1 section */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Tier3Bq;

static void tier3_init(Tier3Bq *bq, double b0d, double b1d, double b2d, double a1d, double a2d, int from_f32) {
    float b0 = (float)b0d, b1 = (float)b1d, b2 = (float)b2d, a1 = (float)a1d, a2 = (float)a2d;
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0; bq->z2 = 0;
    double tb0 = from_f32 ? (double)b0 : b0d;
    double tb1 = from_f32 ? (double)b1 : b1d;
    double tb2 = from_f32 ? (double)b2 : b2d;
    double ta1 = from_f32 ? (double)a1 : a1d;
    double ta2 = from_f32 ? (double)a2 : a2d;

    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = tb0 * xi + z1d;
        z1d = tb1 * xi - ta1 * out + z2d;
        z2d = tb2 * xi - ta2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -ta1;
    C2d[0] = 0.0; C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -ta1 * C1d[i - 1] - ta2 * C1d[i - 2];
        C2d[i] = -ta1 * C2d[i - 1] - ta2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i] = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

static void tier3_process(Tier3Bq *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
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
        const float *xb = x + i;
        float *yb = y + i;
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
    for (; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * yi);
        y[i] = yi;
    }
    bq->z1 = z1; bq->z2 = z2;
}

int main(void) {
    const size_t N = 512;
    float in_buf[16][512], ref_buf[16][512], my_buf[16][512];
    float *in_ptrs[16], *ref_ptrs[16], *my_ptrs[16];
    for (size_t c = 0; c < 16; c++) {
        gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));
        in_ptrs[c] = in_buf[c];
        ref_ptrs[c] = ref_buf[c];
        my_ptrs[c] = my_buf[c];
    }

    double coeffs[32 * 16 * 5];

    printf("=== 1. Multi-section bs=1 check (C=1..8, S=1,2,4,8,23) ===\n");
    size_t secs[] = {1, 2, 3, 4, 8, 23};
    for (size_t C = 1; C <= 8; C++) {
        printf("C=%zu:", C);
        for (size_t si = 0; si < 6; si++) {
            size_t S = secs[si];
            fill_coeffs(coeffs, S, C);
            run_vdsp(coeffs, S, C, in_ptrs, ref_ptrs, N, 1, 1, 1);
            run_tdf2_bs1(coeffs, S, C, in_ptrs, my_ptrs, N);
            int d = 0;
            for (size_t c = 0; c < C; c++)
                for (size_t i = 0; i < N; i++)
                    if (f2u(ref_buf[c][i]) != f2u(my_buf[c][i])) d++;
            printf(" S=%zu(%d)", S, d);
        }
        printf("\n");
    }

    printf("\n=== 2. Strides (IX, IY) and in-place check for C=2,4 S=8 bs=512 & bs=1 ===\n");
    {
        float inter_in[512 * 4], inter_out[512 * 4];
        for (size_t i = 0; i < N; i++)
            for (size_t c = 0; c < 4; c++)
                inter_in[i * 4 + c] = in_buf[c][i];
        fill_coeffs(coeffs, 8, 4);
        /* Reference planar bs=512 */
        run_vdsp(coeffs, 8, 4, in_ptrs, ref_ptrs, N, 512, 1, 1);
        /* Interleaved stride=4 */
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 8, 4);
        const float *ins4[4] = {inter_in, inter_in+1, inter_in+2, inter_in+3};
        float *outs4[4] = {inter_out, inter_out+1, inter_out+2, inter_out+3};
        vDSP_biquadm(st, ins4, 4, outs4, 4, N);
        vDSP_biquadm_DestroySetup(st);
        int d_str = 0;
        for (size_t c = 0; c < 4; c++)
            for (size_t i = 0; i < N; i++)
                if (f2u(ref_buf[c][i]) != f2u(inter_out[i * 4 + c])) d_str++;
        /* In-place planar */
        memcpy(my_buf, in_buf, sizeof(my_buf));
        st = vDSP_biquadm_CreateSetup(coeffs, 8, 4);
        const float *in_ip[4] = {my_buf[0], my_buf[1], my_buf[2], my_buf[3]};
        float *out_ip[4] = {my_buf[0], my_buf[1], my_buf[2], my_buf[3]};
        vDSP_biquadm(st, in_ip, 1, out_ip, 1, N);
        vDSP_biquadm_DestroySetup(st);
        int d_ip = 0;
        for (size_t c = 0; c < 4; c++)
            for (size_t i = 0; i < N; i++)
                if (f2u(ref_buf[c][i]) != f2u(my_buf[c][i])) d_ip++;
        printf("C=4 S=8 bs=512: stride4_vs_stride1=%d, inplace_vs_oop=%d\n", d_str, d_ip);
    }

    printf("\n=== 3. C=1 multi-section block-size map (S=1,2,3,4,8) ===\n");
    for (size_t si = 0; si < 5; si++) {
        size_t S = secs[si];
        fill_coeffs(coeffs, S, 1);
        float *pin[1] = {in_buf[0]}, *pout[1] = {ref_buf[0]};
        run_vdsp(coeffs, S, 1, pin, pout, N, 512, 1, 1);
        printf("C=1 S=%zu:", S);
        size_t bss[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 32, 64};
        for (size_t bi = 0; bi < 12; bi++) {
            float *pout2[1] = {my_buf[0]};
            run_vdsp(coeffs, S, 1, pin, pout2, N, bss[bi], 1, 1);
            int d = 0;
            for (size_t i = 0; i < N; i++)
                if (f2u(ref_buf[0][i]) != f2u(my_buf[0][i])) d++;
            printf(" %zu:%s", bss[bi], d == 0 ? "OK" : "diff");
        }
        printf("\n");
    }

    printf("\n=== 4. Test Tier3Bq (VbBiquad-style) vs C=1 S=1 at bs=4, 8, 512 ===\n");
    fill_coeffs(coeffs, 1, 1);
    for (int from_f32 = 0; from_f32 <= 1; from_f32++) {
        size_t test_bs[3] = {4, 8, 512};
        printf("from_f32=%d:", from_f32);
        for (int bi = 0; bi < 3; bi++) {
            size_t bs = test_bs[bi];
            float *pin[1] = {in_buf[0]}, *pout[1] = {ref_buf[0]};
            run_vdsp(coeffs, 1, 1, pin, pout, N, bs, 1, 1);
            Tier3Bq bq;
            tier3_init(&bq, coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], from_f32);
            for (size_t off = 0; off < N; off += bs) {
                size_t m = (off + bs <= N) ? bs : (N - off);
                tier3_process(&bq, in_buf[0] + off, my_buf[0] + off, m);
            }
            int d = 0, mu = 0;
            for (size_t i = 0; i < N; i++) {
                if (f2u(ref_buf[0][i]) != f2u(my_buf[0][i])) {
                    d++;
                    int u = ulp_diff(ref_buf[0][i], my_buf[0][i]);
                    if (u > mu) mu = u;
                }
            }
            printf(" bs=%zu(%d diffs, max %du)", bs, d, mu);
        }
        printf("\n");
    }

    return 0;
}
