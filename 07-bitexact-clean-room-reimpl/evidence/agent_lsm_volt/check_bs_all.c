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
    double hd[8], C1d[8], C2d[8], z1d = 0, z2d = 0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1; C1d[1] = -(double)a1; C2d[0] = 0; C2d[1] = 1;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i-1] - (double)a2 * C1d[i-2];
        C2d[i] = -(double)a1 * C2d[i-1] - (double)a2 * C2d[i-2];
    }
    for (int i = 0; i < 8; i++) { bq->H[i] = (float)hd[i]; bq->C1[i] = (float)C1d[i]; bq->C2[i] = (float)C2d[i]; }
}

// mode: 0 = 8W -> 4W -> 1W (normal), 1 = 8W -> 1W (no 4W after 8W), 2 = pad block to bs?
static void biquad_run(Biquad3Tier *bq, const float *x, float *y, size_t n, int mode) {
    float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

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

    if (mode == 0) {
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

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);

    float in2[1031 * 2];
    FILE *fi = fopen("in_1031.f32", "rb"); fread(in2, 4, 1031*2, fi); fclose(fi);
    float x[1031 + 512] = {0};
    for (int i = 352; i < 1031; i++) x[i] = in2[(i - 352) * 2];

    int bss[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 512};
    int nb = sizeof(bss)/sizeof(bss[0]);
    for (int bi = 0; bi < nb; bi++) {
        int bs = bss[bi];
        char fn[128]; snprintf(fn, sizeof(fn), "lsm_1031_bs%d.f32", bs);
        float ref[1031];
        FILE *fr = fopen(fn, "rb"); fread(ref, 4, 1031, fr); fclose(fr);

        for (int pad = 0; pad < 2; pad++) {
            for (int mode = 0; mode < 2; mode++) {
                Biquad3Tier bq; biquad_init(&bq, b0, b1, b2, a1, a2);
                float y[1031 + 512] = {0};
                size_t total = pad ? ((1031 + bs - 1) / bs) * bs : 1031;
                for (size_t pos = 0; pos < total; pos += bs) {
                    size_t n = (pos + bs <= total) ? bs : (total - pos);
                    biquad_run(&bq, x + pos, y + pos, n, mode);
                }
                int diffs = 0, first = -1;
                for (int i = 0; i < 1031; i++) {
                    if (bits(y[i]) != bits(ref[i])) { if (first < 0) first = i; diffs++; }
                }
                if (diffs == 0 || (pad == 0 && mode == 0))
                    printf("bs=%3d pad=%d mode=%d: diffs=%4d/1031 first=%d\n", bs, pad, mode, diffs, first);
            }
        }
    }

    // Also check tiny impulse bs=4 and bs=8!
    printf("\n=== Tiny impulse (1e-42) bs=4 and bs=8 ===\n");
    float xt[1024] = {0}; xt[352] = 1e-42f;
    for (int bi = 0; bi < 2; bi++) {
        int bs = (bi == 0) ? 4 : 8;
        char fn[128]; snprintf(fn, sizeof(fn), "lsm_tiny_bs%d.f32", bs);
        float ref[1024];
        FILE *fr = fopen(fn, "rb"); fread(ref, 4, 1024, fr); fclose(fr);
        Biquad3Tier bq; biquad_init(&bq, b0, b1, b2, a1, a2);
        float y[1024] = {0};
        for (size_t pos = 0; pos < 1024; pos += bs) biquad_run(&bq, xt + pos, y + pos, bs, 0);
        int diffs = 0, negz = 0;
        for (int i = 0; i < 1024; i++) {
            if (bits(y[i]) != bits(ref[i])) {
                diffs++;
                if (y[i] == 0.0f && ref[i] == 0.0f) negz++;
                if (diffs <= 10)
                    printf("  tiny bs=%d idx=%d (lane %d): pred=%08x ref=%08x\n", bs, i, i%bs, bits(y[i]), bits(ref[i]));
            }
        }
        printf("tiny bs=%d: diffs=%d (negz=%d)\n", bs, diffs, negz);
    }
    return 0;
}
