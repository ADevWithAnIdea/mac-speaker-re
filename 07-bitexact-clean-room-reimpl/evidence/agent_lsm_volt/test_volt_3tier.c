#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Biquad3Tier;

static void biquad_init(Biquad3Tier *bq, float b0, float b1, float b2, float a1, float a2, float y_init) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    // Steady state for y_init with b1=b2=a2=0, a1=-r: z1 = r * y_init, z2 = 0
    bq->z1 = (-a1) * y_init;
    bq->z2 = 0.0f;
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
    for (int i = 0; i < 8; i++) {
        bq->H[i]  = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

static void biquad_run(Biquad3Tier *bq, const float *x, float *y, size_t n) {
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

static void check_pg6(const char *fn, int bs, int n_total) {
    float ref2[2048];
    FILE *f = fopen(fn, "rb");
    size_t nr = fread(ref2, 4, n_total, f);
    fclose(f);
    size_t nf = nr / 2;
    float ref[1024];
    for (size_t i = 0; i < nf; i++) ref[i] = ref2[i * 2];

    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float g_start = 1.0f;
    float g_end = expf((float)(-6.0 * log(10.0) / 20.0));

    // Build ramp for block 0 of length bs, then constant g_end for subsequent blocks!
    Biquad3Tier bq;
    biquad_init(&bq, b, 0.0f, 0.0f, -r, 0.0f, g_start);
    float y[1024] = {0};
    for (int pos = 0; pos < (int)nf; pos += bs) {
        int n = (pos + bs <= (int)nf) ? bs : ((int)nf - pos);
        float x[512];
        if (pos == 0 && n > 1) {
            float step = (g_end - g_start) / (float)(n - 1);
            for (int i = 0; i < n - 1; i++) x[i] = g_start + (float)i * step;
            x[n - 1] = g_end;
        } else {
            for (int i = 0; i < n; i++) x[i] = g_end;
        }
        biquad_run(&bq, x, y + pos, n);
    }

    int diffs = 0, first = -1, max_ulp = 0;
    for (int i = 0; i < (int)nf; i++) {
        uint32_t a = bits(y[i]), c = bits(ref[i]);
        if (a != c) {
            if (first < 0) first = i;
            diffs++;
            int u = (int)(a - c); if (u < 0) u = -u;
            if (u > max_ulp) max_ulp = u;
            if (diffs <= 8)
                printf("  diff idx=%d (lane %d): pred=%08x ref=%08x (%+d)\n", i, i%bs, a, c, (int)(a-c));
        }
    }
    printf("  => %-20s (bs=%d, nf=%zu): diffs=%d/%zu max_ulp=%d first=%d\n", strrchr(fn, '/')+1, bs, nf, diffs, nf, max_ulp, first);
}

int main(void) {
    check_pg6("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/pg6_bs4_512.f32", 4, 1024);
    check_pg6("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/pg6_bs8_512.f32", 8, 1024);
    check_pg6("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/pg6_bs2.f32", 2, 128);
    check_pg6("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/pg6_bs4.f32", 4, 128);
    check_pg6("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/pg6_bs7.f32", 7, 128);
    return 0;
}
