#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void check_q1_twiddles(int N) {
    int half = N / 2;
    int q = N / 4;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = calloc(half, sizeof(float));
    float *im = calloc(half, sizeof(float));
    im[0] = 1.0f;
    DSPSplitComplex c = {r, im};
    vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);

    // Check k=1..q-1 against cosf(k * step_f), and also against recurrence or double
    float step_f = (float)(2.0 * M_PI / N);
    int d_stepf = 0, d_flt = 0, d_dbl = 0;
    for (int k = 1; k < q; k++) {
        float cr = r[k] * 0.5f;
        float sr = -im[k] * 0.5f;
        if (f2u(cr) != f2u(cosf(k * step_f)) || f2u(sr) != f2u(sinf(k * step_f))) d_stepf++;
        if (f2u(cr) != f2u(cosf((float)(2.0 * M_PI * k / N))) || f2u(sr) != f2u(sinf((float)(2.0 * M_PI * k / N)))) d_flt++;
        if (f2u(cr) != f2u((float)cos(2.0 * M_PI * k / N)) || f2u(sr) != f2u((float)sin(2.0 * M_PI * k / N))) d_dbl++;
    }
    // Check k = q specifically!
    float cr_q = r[q] * 0.5f;
    float sr_q = -im[q] * 0.5f;
    printf("N=%4d Q1(1..%d): cosf(k*step_f)=%d cosf(flt)=%d dbl=%d | k=q: cr=%08x (-cosf(q*step_f)=%08x) sr=%08x\n",
           N, q - 1, d_stepf, d_flt, d_dbl, f2u(cr_q), f2u(-cosf(q * step_f)), f2u(sr_q));

    if (d_stepf > 0) {
        int shown = 0;
        for (int k = 1; k < q && shown < 8; k++) {
            float cr = r[k] * 0.5f, sr = -im[k] * 0.5f;
            float cb = cosf(k * step_f), sb = sinf(k * step_f);
            if (f2u(cr) != f2u(cb) || f2u(sr) != f2u(sb)) {
                printf("  k=%3d: actual=(%08x,%08x) cosf(k*step_f)=(%08x,%08x) dbl=(%08x,%08x)\n",
                       k, f2u(cr), f2u(sr), f2u(cb), f2u(sb),
                       f2u((float)cos(2.0*M_PI*k/N)), f2u((float)sin(2.0*M_PI*k/N)));
                shown++;
            }
        }
    }
    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void check_fwd_and_inv_vs_zip(int N) {
    int half = N / 2;
    int q = N / 4;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float step_f = (float)(2.0 * M_PI / N);

    // Test 20 random vectors + edge cases (zeros, signed zeros)
    int fwd_diffs = 0, inv_diffs_v0 = 0, inv_diffs_v1 = 0, inv_diffs_v2 = 0;
    float *in_r = calloc(half, sizeof(float));
    float *in_i = calloc(half, sizeof(float));
    float *ref_r = calloc(half, sizeof(float));
    float *ref_i = calloc(half, sizeof(float));
    float *u_r = calloc(half, sizeof(float));
    float *u_i = calloc(half, sizeof(float));

    uint32_t rng = 0x99887766u + N;
    for (int trial = 0; trial < 20; trial++) {
        for (int i = 0; i < half; i++) {
            if (trial == 0) { in_r[i] = (i == 0) ? 1.0f : 0.0f; in_i[i] = 0.0f; }
            else {
                rng = rng * 1664525u + 1013904223u;
                in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
                rng = rng * 1664525u + 1013904223u;
                in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            }
        }

        // --- FORWARD ---
        memcpy(ref_r, in_r, half * sizeof(float));
        memcpy(ref_i, in_i, half * sizeof(float));
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zrip(setup, &ref, 1, log2n, kFFTDirection_Forward);

        memcpy(u_r, in_r, half * sizeof(float));
        memcpy(u_i, in_i, half * sizeof(float));
        DSPSplitComplex uc = {u_r, u_i};
        vDSP_fft_zip(setup, &uc, 1, log2n - 1, kFFTDirection_Forward);

        float dc = (u_r[0] + u_i[0]) * 2.0f;
        float nyq = (u_r[0] - u_i[0]) * 2.0f;
        u_r[0] = dc;
        u_i[0] = nyq;
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float ar = u_r[k] + u_r[m];
            float ai = u_i[k] - u_i[m];
            float br = u_i[k] + u_i[m];
            float bi = u_r[m] - u_r[k];
            float c = cosf((float)k * step_f);
            float s = sinf((float)k * step_f);
            float tr = c * br + s * bi;
            float ti = c * bi - s * br;
            u_r[k] = ar + tr;
            u_i[k] = ai + ti;
            u_r[m] = ar - tr;
            u_i[m] = ti - ai;
        }
        for (int i = 0; i < half; i++) {
            if (f2u(ref_r[i]) != f2u(u_r[i])) fwd_diffs++;
            if (f2u(ref_i[i]) != f2u(u_i[i])) fwd_diffs++;
        }

        // --- INVERSE ---
        memcpy(ref_r, in_r, half * sizeof(float));
        memcpy(ref_i, in_i, half * sizeof(float));
        vDSP_fft_zrip(setup, &ref, 1, log2n, kFFTDirection_Inverse);

        // Variant 0: pack (no FMA) then zip(INV)
        for (int v = 0; v < 3; v++) {
            memcpy(u_r, in_r, half * sizeof(float));
            memcpy(u_i, in_i, half * sizeof(float));
            float z0r = u_r[0] + u_i[0];
            float z0i = u_r[0] - u_i[0];
            u_r[0] = z0r;
            u_i[0] = z0i;
            for (int k = 1; k <= q; k++) {
                int m = half - k;
                float ar = u_r[k] + u_r[m];
                float ai = u_i[k] - u_i[m];
                float dr = u_r[k] - u_r[m];
                float di = u_i[k] + u_i[m];
                float c = cosf((float)k * step_f);
                float s = sinf((float)k * step_f);
                // Inverse pack:
                // E[k] = (X[k] + conj(X[m]))/2 = (ar + i*ai)/2
                // O[k] = (X[k] - conj(X[m]))/2 * exp(+i*2pi*k/N) = (dr + i*di)/2 * (c + i*s)
                // Z[k] = 2*(E[k] + i*O[k]) = (ar - (s*dr + c*di)) + i*(ai + (c*dr - s*di))
                // Wait: check signs!
                // i * (dr + i*di) * (c + i*s) = i * ((c*dr - s*di) + i*(s*dr + c*di))
                //                             = -(s*dr + c*di) + i*(c*dr - s*di)
                // And Z[m] = conj(E[k] - i*O[k])*2 = (ar + (s*dr + c*di)) + i*((c*dr - s*di) - ai)
                float tr, ti;
                if (v == 0) {
                    tr = c * di + s * dr;
                    ti = c * dr - s * di;
                    u_r[k] = ar - tr;
                    u_i[k] = ai + ti;
                    u_r[m] = ar + tr;
                    u_i[m] = ti - ai;
                } else if (v == 1) {
                    // Notice if k==m, u_r[m] overwrites u_r[k]! What if we write m FIRST or k FIRST?
                    tr = c * di + s * dr;
                    ti = c * dr - s * di;
                    u_r[m] = ar + tr;
                    u_i[m] = ti - ai;
                    u_r[k] = ar - tr;
                    u_i[k] = ai + ti;
                } else {
                    // What if br = u_i[k] + u_i[m], bi = u_r[m] - u_r[k] (same as fwd!), with -s?
                    float bi = u_r[m] - u_r[k];
                    tr = c * di - s * bi; // = c*di + s*dr
                    ti = -c * bi - s * di; // = c*dr - s*di
                    // Using -c, +s?
                    tr = -(c * di) + s * bi; // -(c*di + s*dr)
                    ti = -(c * bi) - s * di; // c*dr - s*di
                    u_r[k] = ar + tr;
                    u_i[k] = ai + ti;
                    u_r[m] = ar - tr;
                    u_i[m] = ti - ai;
                }
            }
            vDSP_fft_zip(setup, &uc, 1, log2n - 1, kFFTDirection_Inverse);
            int *cnt = (v == 0) ? &inv_diffs_v0 : (v == 1) ? &inv_diffs_v1 : &inv_diffs_v2;
            for (int i = 0; i < half; i++) {
                if (f2u(ref_r[i]) != f2u(u_r[i])) (*cnt)++;
                if (f2u(ref_i[i]) != f2u(u_i[i])) (*cnt)++;
            }
        }
    }
    printf("N=%4d (20 trials): FWD_diffs=%d INV_v0=%d INV_v1=%d INV_v2=%d\n",
           N, fwd_diffs, inv_diffs_v0, inv_diffs_v1, inv_diffs_v2);

    free(in_r); free(in_i); free(ref_r); free(ref_i); free(u_r); free(u_i);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    int sizes[] = {8, 16, 32, 64, 128, 256};
    for (int i = 0; i < 6; i++) check_q1_twiddles(sizes[i]);
    printf("\n");
    for (int i = 0; i < 6; i++) check_fwd_and_inv_vs_zip(sizes[i]);
    return 0;
}
