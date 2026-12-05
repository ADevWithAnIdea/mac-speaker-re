#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void run_1w(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, int n) {
    float z1=0, z2=0;
    for (int i=0;i<n;i++) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
    }
}

static void run_4w_only(float b0, float b1, float b2, float a1, float a2,
                        const float *H, const float *C1, const float *C2,
                        const float *x, float *y, int n) {
    float z1=0, z2=0;
    int i=0;
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k=0;k<4;k++) {
            float acc = H[k]*xb[0];
            for (int j=1;j<=k;j++) acc = fmaf(H[k-j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2*xb[2])));
        z2 = fmaf(-a2, yb[3], b2*xb[3]);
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
}

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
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
    float H[8], C1[8], C2[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; C2[i] = (float)C2d[i]; }

    float in2[1031 * 2];
    FILE *fi = fopen("in_1031.f32", "rb"); fread(in2, 4, 1031*2, fi); fclose(fi);
    float x[1031 + 32] = {0};
    for (int i = 352; i < 1031; i++) x[i] = in2[(i - 352) * 2];

    float y1[1031], y4[1031];
    run_1w(b0, b1, b2, a1, a2, x, y1, 1031);
    run_4w_only(b0, b1, b2, a1, a2, H, C1, C2, x, y4, 1031);

    int bss[] = {5, 6, 7, 9, 10, 12, 13, 14, 15};
    for (int bi = 0; bi < 9; bi++) {
        int bs = bss[bi];
        char fn[128]; snprintf(fn, sizeof(fn), "lsm_1031_bs%d.f32", bs);
        float ref[1031];
        FILE *fr = fopen(fn, "rb"); fread(ref, 4, 1031, fr); fclose(fr);
        int d1=0, d4=0;
        for (int i=0;i<1031;i++) {
            if (bits(y1[i]) != bits(ref[i])) d1++;
            if (bits(y4[i]) != bits(ref[i])) d4++;
        }
        printf("bs=%2d: vs_pure_1w=%4d  vs_pure_4w=%4d\n", bs, d1, d4);
        // Print first few samples around 352..365 for bs=5, 6, 12
        if (bs == 5 || bs == 6 || bs == 12) {
            printf("  [352..360] bs=%d: ", bs);
            for (int i=352; i<360; i++) {
                printf("%d:(%d,%d) ", i, (int)(bits(ref[i])-bits(y1[i])), (int)(bits(ref[i])-bits(y4[i])));
            }
            printf("\n");
        }
    }

    // Check tiny bs=4 vs bs=8 around idx 416..424!
    printf("\n=== tiny bs=4 vs bs=8 at idx 416..423 ===\n");
    float t4[1024], t8[1024];
    FILE *f4 = fopen("lsm_tiny_bs4.f32", "rb"); fread(t4, 4, 1024, f4); fclose(f4);
    FILE *f8 = fopen("lsm_tiny_bs8.f32", "rb"); fread(t8, 4, 1024, f8); fclose(f8);
    for (int i=416; i<424; i++) printf("  idx=%d: t4=%08x t8=%08x\n", i, bits(t4[i]), bits(t8[i]));
    return 0;
}
