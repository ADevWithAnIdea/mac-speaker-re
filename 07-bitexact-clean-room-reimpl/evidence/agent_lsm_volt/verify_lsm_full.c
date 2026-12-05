#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Biquad3Tier;

static void biquad_init(Biquad3Tier *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0.0f; bq->z2 = 0.0f;
    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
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
        C1d[i] = -(double)a1 * C1d[i-1] - (double)a2 * C1d[i-2];
        C2d[i] = -(double)a1 * C2d[i-1] - (double)a2 * C2d[i-2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i]  = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

static void biquad_process_block(Biquad3Tier *bq, const float *x, float *y, size_t n) {
    float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

    // 8-wide tier
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k-1], xb[1], A);
            A = fmaf(H[k-2], xb[2], A);
            A = fmaf(H[k-3], xb[3], A);
            A = fmaf(C1[k], z1, A);

            float B = H[k-4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k-5], xb[5], B);
            if (k >= 6) B = fmaf(H[k-6], xb[6], B);
            if (k >= 7) B = fmaf(H[k-7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }

    // 4-wide tier
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }

    // Scalar tail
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

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);

    // Test 1: lsm_sys_bs8.f32 (4096 samples, closed-loop!)
    {
        FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
        float in2[4096*2]; fread(in2, sizeof(float), 4096*2, fi); fclose(fi);
        float x[4096] = {0}, y[4096] = {0}, ref8[4096];
        for (int i = 352; i < 4096; i++) x[i] = in2[(i-352)*2];
        FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/lsm_sys_bs8.f32", "rb");
        fread(ref8, 4, 4096, f); fclose(f);

        Biquad3Tier bq;
        biquad_init(&bq, b0, b1, b2, a1, a2);
        for (size_t b = 0; b < 4096; b += 8) {
            biquad_process_block(&bq, x + b, y + b, 8);
        }
        int diffs = 0, first = -1;
        for (int i = 0; i < 4096; i++) {
            if (bits(y[i]) != bits(ref8[i])) { if (first < 0) first = i; diffs++; }
        }
        printf("Test 1 (lsm_sys_bs8.f32, 4096): diffs=%d/4096 first=%d\n", diffs, first);
    }

    // Test 2: Full system_sounds lsm_poff.f32 (613,134 frames x 4 ch = 2,452,536 floats!)
    {
        FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
        fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
        size_t nf = bi / (2 * sizeof(float));
        float *in2 = malloc(bi); fread(in2, 1, bi, fi); fclose(fi);

        FILE *fr = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/lsm_poff.f32", "rb");
        float *ref4 = malloc(nf * 4 * sizeof(float)); fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);

        float *xL = calloc(nf, sizeof(float)), *xR = calloc(nf, sizeof(float));
        for (size_t i = 352; i < nf; i++) {
            xL[i] = in2[(i - 352) * 2 + 0];
            xR[i] = in2[(i - 352) * 2 + 1];
        }
        float *yL = calloc(nf, sizeof(float)), *yR = calloc(nf, sizeof(float));
        Biquad3Tier bqL, bqR;
        biquad_init(&bqL, b0, b1, b2, a1, a2);
        biquad_init(&bqR, b0, b1, b2, a1, a2);
        for (size_t pos = 0; pos < nf; pos += 512) {
            size_t n = (pos + 512 <= nf) ? 512 : (nf - pos);
            biquad_process_block(&bqL, xL + pos, yL + pos, n);
            biquad_process_block(&bqR, xR + pos, yR + pos, n);
        }

        size_t diffs[4] = {0};
        long first[4] = {-1, -1, -1, -1};
        for (size_t i = 0; i < nf; i++) {
            float pred[4] = { yL[i], yR[i], xL[i], xR[i] };
            for (int c = 0; c < 4; c++) {
                if (bits(pred[c]) != bits(ref4[i * 4 + c])) {
                    if (first[c] < 0) first[c] = (long)i;
                    diffs[c]++;
                }
            }
        }
        printf("Test 2 (FULL lsm_poff.f32, %zu frames x 4 ch = %zu floats):\n", nf, nf*4);
        for (int c = 0; c < 4; c++) {
            printf("  ch%d: diffs=%zu/%zu first=%ld\n", c, diffs[c], nf, first[c]);
        }
        free(in2); free(ref4); free(xL); free(xR); free(yL); free(yR);
    }
    return 0;
}
