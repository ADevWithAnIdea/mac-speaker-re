#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void dump_zrip_impulses(int N) {
    int half = N / 2;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = calloc(half, sizeof(float));
    float *im = calloc(half, sizeof(float));

    printf("=== vDSP_fft_zrip N=%d FWD impulses ===\n", N);
    for (int k = 0; k < N; k++) {
        memset(r, 0, half * sizeof(float));
        memset(im, 0, half * sizeof(float));
        if ((k & 1) == 0) r[k/2] = 1.0f;
        else im[k/2] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Forward);
        printf("x[%d]=1:", k);
        for (int m = 0; m < half; m++) {
            printf(" [%d](%.9g %08x, %.9g %08x)", m, r[m], f2u(r[m]), im[m], f2u(im[m]));
        }
        printf("\n");
    }

    printf("=== vDSP_fft_zrip N=%d INV impulses ===\n", N);
    for (int k = 0; k < N; k++) {
        memset(r, 0, half * sizeof(float));
        memset(im, 0, half * sizeof(float));
        if (k < half) r[k] = 1.0f;
        else im[k - half] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zrip(setup, &c, 1, log2n, kFFTDirection_Inverse);
        printf("%s[%d]=1:", k < half ? "R" : "I", k < half ? k : k - half);
        for (int m = 0; m < half; m++) {
            printf(" [%d](%.9g %08x, %.9g %08x)", m, r[m], f2u(r[m]), im[m], f2u(im[m]));
        }
        printf("\n");
    }

    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void probe_zip_vs_zrip(int N) {
    int half = N / 2;
    int log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r1 = calloc(half, sizeof(float));
    float *i1 = calloc(half, sizeof(float));
    float *r2 = calloc(half, sizeof(float));
    float *i2 = calloc(half, sizeof(float));

    uint32_t rng = 0x12345678u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u;
        r1[i] = r2[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u;
        i1[i] = i2[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }

    DSPSplitComplex c1 = {r1, i1};
    vDSP_fft_zrip(setup, &c1, 1, log2n, kFFTDirection_Forward);

    DSPSplitComplex c2 = {r2, i2};
    vDSP_fft_zip(setup, &c2, 1, log2n - 1, kFFTDirection_Forward);

    // Unpack c2 in float64 to check closeness, and also in float32
    int max_ulp_f32 = 0, diffs_f32 = 0;
    float *u_r = calloc(half, sizeof(float));
    float *u_i = calloc(half, sizeof(float));
    u_r[0] = (r2[0] + i2[0]) * 2.0f;
    u_i[0] = (r2[0] - i2[0]) * 2.0f;
    for (int k = 1; k < half / 2; k++) {
        int m = half - k;
        float ar = r2[k] + r2[m];
        float ai = i2[k] - i2[m];
        float br = i2[k] + i2[m];
        float bi = r2[m] - r2[k];
        float c = (float)cos(2.0 * M_PI * k / N);
        float s = (float)sin(2.0 * M_PI * k / N);
        // X[k] = A + (c - i s) * B
        float tr = c * br + s * bi;
        float ti = c * bi - s * br;
        u_r[k] = ar + tr;
        u_i[k] = ai + ti;
        u_r[m] = ar - tr;
        u_i[m] = ti - ai;
    }
    if (half >= 2) {
        u_r[half/2] = r2[half/2] * 2.0f;
        u_i[half/2] = -i2[half/2] * 2.0f;
    }
    // Note: in vDSP_fft_zrip, is X[N/4] = 2*r2[N/4], -2*i2[N/4]? Check!
    for (int k = 0; k < half; k++) {
        int dr = abs((int)f2u(r1[k]) - (int)f2u(u_r[k]));
        int di = abs((int)f2u(i1[k]) - (int)f2u(u_i[k]));
        if (dr > max_ulp_f32) max_ulp_f32 = dr;
        if (di > max_ulp_f32) max_ulp_f32 = di;
        if (dr) diffs_f32++;
        if (di) diffs_f32++;
    }
    printf("N=%4d: zip+unpack vs zrip: diffs=%d/%d max_ulp=%d | DC: zrip=(%.9g,%.9g) unp=(%.9g,%.9g) | mid: zrip=(%.9g,%.9g) unp=(%.9g,%.9g)\n",
           N, diffs_f32, N, max_ulp_f32,
           r1[0], i1[0], u_r[0], u_i[0],
           r1[half/2], i1[half/2], u_r[half/2], u_i[half/2]);

    free(r1); free(i1); free(r2); free(i2); free(u_r); free(u_i);
    vDSP_destroy_fftsetup(setup);
}

static void probe_n8_add_tree(void) {
    printf("\n=== N=8 DC addition tree probe ===\n");
    // Put +1, -1, 2^-24 in all triples of positions (a, b, c) in 0..7!
    // If DC = (((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7))), etc., we can read out the EXACT parenthesization!
    FFTSetup setup = vDSP_create_fftsetup(3, kFFTRadix2);
    float eps = 0x1p-24f;
    for (int a = 0; a < 8; a++) {
        for (int b = a + 1; b < 8; b++) {
            for (int c = 0; c < 8; c++) {
                if (c == a || c == b) continue;
                float r[4] = {0}, im[4] = {0};
                float x[8] = {0};
                x[a] = 1.0f; x[b] = -1.0f; x[c] = eps;
                for (int i = 0; i < 4; i++) { r[i] = x[2*i]; im[i] = x[2*i+1]; }
                DSPSplitComplex sc = {r, im};
                vDSP_fft_zrip(setup, &sc, 1, 3, kFFTDirection_Forward);
                // If (a,b) cancel BEFORE adding c, DC = 2*eps (nonzero). If c is added to a or b first, it's absorbed (0.0)!
                if (r[0] != 0.0f) {
                    // Only print pairs (a,b) where ALL c survive, or list surviving c
                }
            }
        }
    }
    // Print compact table: for each pair (a, b) with x[a]=1, x[b]=-1, which c survive (r[0] != 0)?
    printf("Pairs (a,b) with x[a]=+1, x[b]=-1; surviving c (x[c]=2^-24) in DC (r[0]) and Nyquist (i[0]):\n");
    for (int a = 0; a < 8; a++) {
        for (int b = a + 1; b < 8; b++) {
            printf("  (%d,%d) DC:", a, b);
            for (int c = 0; c < 8; c++) {
                if (c == a || c == b) continue;
                float x[8] = {0};
                x[a] = 1.0f; x[b] = -1.0f; x[c] = eps;
                float r[4], im[4];
                for (int i = 0; i < 4; i++) { r[i] = x[2*i]; im[i] = x[2*i+1]; }
                DSPSplitComplex sc = {r, im};
                vDSP_fft_zrip(setup, &sc, 1, 3, kFFTDirection_Forward);
                if (r[0] != 0.0f) printf("%d", c);
            }
            printf("  NYQ:");
            for (int c = 0; c < 8; c++) {
                if (c == a || c == b) continue;
                float x[8] = {0};
                x[a] = 1.0f; x[b] = ((a^b)&1) ? 1.0f : -1.0f; x[c] = eps;
                float r[4], im[4];
                for (int i = 0; i < 4; i++) { r[i] = x[2*i]; im[i] = x[2*i+1]; }
                DSPSplitComplex sc = {r, im};
                vDSP_fft_zrip(setup, &sc, 1, 3, kFFTDirection_Forward);
                if (im[0] != 0.0f) printf("%d", c);
            }
            printf("\n");
        }
    }
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    dump_zrip_impulses(8);
    printf("\n=== zip + unpack vs zrip ===\n");
    int sizes[] = {8, 16, 32, 64, 128, 256};
    for (int i = 0; i < 6; i++) probe_zip_vs_zrip(sizes[i]);
    probe_n8_add_tree();
    return 0;
}
