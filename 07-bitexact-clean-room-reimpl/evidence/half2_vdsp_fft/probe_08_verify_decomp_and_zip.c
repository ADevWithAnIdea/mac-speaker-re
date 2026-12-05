#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void verify_zrip_decomp_1000(int N) {
    int half = N / 2, q = N / 4;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);

    // Extract exact unpack twiddles from x[1]=1 (FWD)
    float *tw_c = calloc(q + 1, sizeof(float));
    float *tw_s = calloc(q + 1, sizeof(float));
    {
        float *r = calloc(half, sizeof(float));
        float *im = calloc(half, sizeof(float));
        im[0] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);
        for (int k = 1; k < q; k++) {
            tw_c[k] = r[k] * 0.5f;
            tw_s[k] = -im[k] * 0.5f;
        }
        // For k=q, r[q]/2 = -c_q (because m=q overwrites k=q with ar - tr)!
        tw_c[q] = -r[q] * 0.5f;
        tw_s[q] = -im[q] * 0.5f;
        free(r); free(im);
    }

    float *in_r = calloc(half, sizeof(float));
    float *in_i = calloc(half, sizeof(float));
    float *ref_r = calloc(half, sizeof(float));
    float *ref_i = calloc(half, sizeof(float));
    float *u_r = calloc(half, sizeof(float));
    float *u_i = calloc(half, sizeof(float));

    uint32_t rng = 0x13579BDFu + N;
    int fwd_diffs = 0, inv_diffs = 0;
    int use_fma = (N == 8);

    for (int t = 0; t < 1000; t++) {
        for (int i = 0; i < half; i++) {
            if (t == 0) { in_r[i] = 0.0f; in_i[i] = 0.0f; }
            else if (t == 1) { in_r[i] = (i == 0) ? 1.0f : 0.0f; in_i[i] = 0.0f; }
            else {
                rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
                rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            }
        }

        // FWD
        memcpy(ref_r, in_r, half * 4); memcpy(ref_i, in_i, half * 4);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zrip(setup, &ref, 1, log2n, kFFTDirection_Forward);

        memcpy(u_r, in_r, half * 4); memcpy(u_i, in_i, half * 4);
        DSPSplitComplex uc = {u_r, u_i};
        vDSP_fft_zip(setup, &uc, 1, log2n - 1, kFFTDirection_Forward);
        float dc = (u_r[0] + u_i[0]) * 2.0f;
        float nyq = (u_r[0] - u_i[0]) * 2.0f;
        u_r[0] = dc; u_i[0] = nyq;
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float ar = u_r[k] + u_r[m], ai = u_i[k] - u_i[m];
            float br = u_i[k] + u_i[m], bi = u_r[m] - u_r[k];
            float c = tw_c[k], s = tw_s[k];
            float tr = use_fma ? fmaf(c, br, s * bi) : (c * br + s * bi);
            float ti = use_fma ? fmaf(c, bi, -(s * br)) : (c * bi - s * br);
            u_r[k] = ar + tr; u_i[k] = ai + ti;
            u_r[m] = ar - tr; u_i[m] = ti - ai;
        }
        for (int i = 0; i < half; i++) {
            if (f2u(ref_r[i]) != f2u(u_r[i])) fwd_diffs++;
            if (f2u(ref_i[i]) != f2u(u_i[i])) fwd_diffs++;
        }

        // INV
        memcpy(ref_r, in_r, half * 4); memcpy(ref_i, in_i, half * 4);
        vDSP_fft_zrip(setup, &ref, 1, log2n, kFFTDirection_Inverse);

        memcpy(u_r, in_r, half * 4); memcpy(u_i, in_i, half * 4);
        float z0r = u_r[0] + u_i[0], z0i = u_r[0] - u_i[0];
        u_r[0] = z0r; u_i[0] = z0i;
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float ar = u_r[k] + u_r[m], ai = u_i[k] - u_i[m];
            float dr = u_r[k] - u_r[m], di = u_i[k] + u_i[m];
            float c = tw_c[k], s = tw_s[k];
            float tr = use_fma ? fmaf(c, di, s * dr) : (c * di + s * dr);
            float ti = use_fma ? fmaf(c, dr, -(s * di)) : (c * dr - s * di);
            u_r[k] = ar - tr; u_i[k] = ai + ti;
            u_r[m] = ar + tr; u_i[m] = ti - ai;
        }
        vDSP_fft_zip(setup, &uc, 1, log2n - 1, kFFTDirection_Inverse);
        for (int i = 0; i < half; i++) {
            if (f2u(ref_r[i]) != f2u(u_r[i])) inv_diffs++;
            if (f2u(ref_i[i]) != f2u(u_i[i])) inv_diffs++;
        }
    }
    printf("N=%4d (1000 trials, use_fma=%d): FWD_diffs=%d INV_diffs=%d\n", N, use_fma, fwd_diffs, inv_diffs);
    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i); free(u_r); free(u_i);
    vDSP_destroy_fftsetup(setup);
}

static void probe_zip_add_tree(int M) {
    int log2m = __builtin_ctz(M);
    FFTSetup setup = vDSP_create_fftsetup(log2m, kFFTRadix2);
    float *r = calloc(M, sizeof(float));
    float *im = calloc(M, sizeof(float));
    float eps = 0x1p-23f; // Wait: +1.0f + 2^-24 = 1.0f, but -1.0f + 2^-24 != -1.0f!
    // Better probe: put +2.0f at a, -2.0f at b, +2^-24 at c!
    // Because both (+2.0f + 2^-24) == +2.0f AND (-2.0f + 2^-24) == -2.0f!!
    // So c survives (Z[0].re != 0) IF AND ONLY IF a and b cancel BEFORE c is combined with either of them!
    eps = 0x1p-24f;
    printf("\n=== vDSP_fft_zip M=%d DC addition tree (using +2, -2, 2^-24) ===\n", M);
    // For a=0, test each b=1..M-1: count how many c in 0..M-1\{0,b} survive!
    // The partner of 0 at stage 1 has M-2 survivors (ALL c)!
    // Partners at stage 2 have M-4 (or M-3) survivors, etc.!
    for (int b = 1; b < M; b++) {
        int surv = 0;
        for (int c = 1; c < M; c++) {
            if (c == b) continue;
            memset(r, 0, M * 4); memset(im, 0, M * 4);
            r[0] = 2.0f; r[b] = -2.0f; r[c] = eps;
            DSPSplitComplex sc = {r, im};
            vDSP_fft_zip(setup, &sc, 1, log2m, kFFTDirection_Forward);
            if (r[0] != 0.0f) surv++;
        }
        if (surv >= M / 2) {
            printf("  pair (0, %3d): %3d/%3d survivors (missing %2d)\n", b, surv, M - 2, (M - 2) - surv);
        }
    }
    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    printf("=== 1. Verify zrip = zip(N/2) + unpack/pack (1000 trials) ===\n");
    int sizes[] = {8, 16, 32, 64, 128, 256};
    for (int i = 0; i < 6; i++) verify_zrip_decomp_1000(sizes[i]);

    int msizes[] = {4, 8, 16, 32, 64, 128};
    for (int i = 0; i < 6; i++) probe_zip_add_tree(msizes[i]);
    return 0;
}
