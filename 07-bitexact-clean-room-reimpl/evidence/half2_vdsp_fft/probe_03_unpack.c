#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void dump_unpack_twiddles(int N) {
    int half = N / 2;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = calloc(half, sizeof(float));
    float *im = calloc(half, sizeof(float));
    im[0] = 1.0f;
    DSPSplitComplex c = {r, im};
    vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);

    // Compare r[k]/2 and -im[k]/2 against:
    // (a) (float)cos(2*M_PI*k/N), (float)sin(2*M_PI*k/N)
    // (b) cosf(k * (float)(2*M_PI/N)), sinf(k * (float)(2*M_PI/N))
    // (c) cosf((float)(2*M_PI*k/N)), sinf((float)(2*M_PI*k/N))
    // (d) (float)cos((double)k * (double)(float)(2*M_PI/N))
    int da = 0, db = 0, dc = 0, dd = 0;
    float step_f = (float)(2.0 * M_PI / N);
    for (int k = 1; k < half; k++) {
        float cr = r[k] * 0.5f;
        float sr = -im[k] * 0.5f;

        float ca = (float)cos(2.0 * M_PI * k / N);
        float sa = (float)sin(2.0 * M_PI * k / N);
        float cb = cosf((float)k * step_f);
        float sb = sinf((float)k * step_f);
        float cc = cosf((float)(2.0 * M_PI * k / N));
        float sc = sinf((float)(2.0 * M_PI * k / N));
        float cd = (float)cos((double)k * (double)step_f);
        float sd = (float)sin((double)k * (double)step_f);

        if (f2u(cr) != f2u(ca) || f2u(sr) != f2u(sa)) da++;
        if (f2u(cr) != f2u(cb) || f2u(sr) != f2u(sb)) db++;
        if (f2u(cr) != f2u(cc) || f2u(sr) != f2u(sc)) dc++;
        if (f2u(cr) != f2u(cd) || f2u(sr) != f2u(sd)) dd++;
    }
    printf("N=%4d unpack twiddle diffs (k=1..%d): dbl=%d cosf(k*step_f)=%d cosf(float(2pi*k/N))=%d dbl(k*step_f)=%d\n",
           N, half - 1, da, db, dc, dd);
    if (N <= 32) {
        for (int k = 1; k < half; k++) {
            float cr = r[k] * 0.5f, sr = -im[k] * 0.5f;
            float cb = cosf((float)k * step_f), sb = sinf((float)k * step_f);
            float cc = cosf((float)(2.0 * M_PI * k / N)), sc = sinf((float)(2.0 * M_PI * k / N));
            if (f2u(cr) != f2u(cb) || f2u(sr) != f2u(sb) || f2u(cr) != f2u(cc) || f2u(sr) != f2u(sc)) {
                printf("  k=%2d: actual=(%08x,%08x) k*step_f=(%08x,%08x) float_ang=(%08x,%08x) dbl=(%08x,%08x)\n",
                       k, f2u(cr), f2u(sr), f2u(cb), f2u(sb), f2u(cc), f2u(sc),
                       f2u((float)cos(2.0*M_PI*k/N)), f2u((float)sin(2.0*M_PI*k/N)));
            }
        }
    }
    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void test_unpack_formulas(int N) {
    int half = N / 2;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);

    // Extract exact unpack twiddles from x[1]=1
    float *tw_c = calloc(half, sizeof(float));
    float *tw_s = calloc(half, sizeof(float));
    {
        float *r = calloc(half, sizeof(float));
        float *im = calloc(half, sizeof(float));
        im[0] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);
        for (int k = 1; k < half; k++) {
            tw_c[k] = r[k] * 0.5f;
            tw_s[k] = -im[k] * 0.5f;
        }
        free(r); free(im);
    }

    float *in_r = calloc(half, sizeof(float));
    float *in_i = calloc(half, sizeof(float));
    uint32_t rng = 0x55AA0000u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u;
        in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u;
        in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }

    float *ref_r = calloc(half, sizeof(float));
    float *ref_i = calloc(half, sizeof(float));
    memcpy(ref_r, in_r, half * sizeof(float));
    memcpy(ref_i, in_i, half * sizeof(float));
    DSPSplitComplex ref = {ref_r, ref_i};
    vDSP_fft_zrip(setup, &ref, 1, log2n, kFFTDirection_Forward);

    float *z_r = calloc(half, sizeof(float));
    float *z_i = calloc(half, sizeof(float));
    memcpy(z_r, in_r, half * sizeof(float));
    memcpy(z_i, in_i, half * sizeof(float));
    DSPSplitComplex zc = {z_r, z_i};
    vDSP_fft_zip(setup, &zc, 1, log2n - 1, kFFTDirection_Forward);

    // Test multiple unpack variants (FMA orders):
    // Variant 0: non-FMA
    // Variant 1: tr = fmaf(c, br, s * bi), ti = fmaf(c, bi, -(s * br))
    // Variant 2: tr = fmaf(s, bi, c * br), ti = fmaf(-s, br, c * bi)
    // Variant 3: compute with cos, -sin and check sin/cos symmetry (using k vs half-k)
    // Variant 4: standard vDSP unpack with 0.5f before multiply or after
    for (int v = 0; v < 5; v++) {
        float *u_r = calloc(half, sizeof(float));
        float *u_i = calloc(half, sizeof(float));
        u_r[0] = (z_r[0] + z_i[0]) * 2.0f;
        u_i[0] = (z_r[0] - z_i[0]) * 2.0f;
        for (int k = 1; k <= half / 2; k++) {
            int m = half - k;
            float ar = z_r[k] + z_r[m];
            float ai = z_i[k] - z_i[m];
            float br = z_i[k] + z_i[m];
            float bi = z_r[m] - z_r[k];
            float c = tw_c[k];
            float s = tw_s[k];
            float tr, ti;
            if (v == 0) {
                tr = c * br + s * bi;
                ti = c * bi - s * br;
            } else if (v == 1) {
                tr = fmaf(c, br, s * bi);
                ti = fmaf(c, bi, -(s * br));
            } else if (v == 2) {
                tr = fmaf(s, bi, c * br);
                ti = fmaf(-s, br, c * bi);
            } else if (v == 3) {
                // Fused with ar/ai? No, let's test fmaf(c, br, ...) with bi = z_r[k] - z_r[m]
                float bi2 = z_r[k] - z_r[m];
                tr = fmaf(-s, bi2, c * br);
                ti = fmaf(-c, bi2, -(s * br));
            } else {
                // What if tr = fmaf(s, bi, c * br), ti = -fmaf(s, br, -(c * bi))
                float bi2 = z_r[k] - z_r[m];
                tr = fmaf(c, br, -(s * bi2));
                ti = -(fmaf(c, bi2, s * br));
            }
            if (k == m) {
                u_r[k] = ar + tr;
                u_i[k] = ai + ti;
            } else {
                u_r[k] = ar + tr;
                u_i[k] = ai + ti;
                u_r[m] = ar - tr;
                u_i[m] = ti - ai;
            }
        }
        int diffs = 0, max_ulp = 0;
        for (int k = 0; k < half; k++) {
            int dr = abs((int)f2u(ref_r[k]) - (int)f2u(u_r[k]));
            int di = abs((int)f2u(ref_i[k]) - (int)f2u(u_i[k]));
            if (dr) diffs++;
            if (di) diffs++;
            if (dr > max_ulp) max_ulp = dr;
            if (di > max_ulp) max_ulp = di;
        }
        printf("N=%4d FWD variant %d: diffs=%d/%d max_ulp=%d\n", N, v, diffs, N, max_ulp);
        if (v == 1 && N <= 16 && diffs > 0) {
            for (int k = 0; k < half; k++) {
                if (f2u(ref_r[k]) != f2u(u_r[k]) || f2u(ref_i[k]) != f2u(u_i[k])) {
                    printf("   k=%d ref=(%08x,%08x) u=(%08x,%08x)\n", k,
                           f2u(ref_r[k]), f2u(ref_i[k]), f2u(u_r[k]), f2u(u_i[k]));
                }
            }
        }
        free(u_r); free(u_i);
    }

    free(tw_c); free(tw_s); free(in_r); free(in_i); free(ref_r); free(ref_i); free(z_r); free(z_i);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    int sizes[] = {8, 16, 32, 64, 128, 256};
    for (int i = 0; i < 6; i++) dump_unpack_twiddles(sizes[i]);
    printf("\n");
    for (int i = 0; i < 6; i++) test_unpack_formulas(sizes[i]);
    return 0;
}
