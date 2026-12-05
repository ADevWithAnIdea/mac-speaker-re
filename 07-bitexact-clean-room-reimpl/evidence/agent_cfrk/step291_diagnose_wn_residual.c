#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    return ia - ib;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x[1024], r1[1024], r4[1024], r16[1024], y0[49];
    snprintf(path, sizeof(path), "%s/os1_wn_in.f32", dir); FILE *f = fopen(path, "rb"); fread(x, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs1.f32", dir); f = fopen(path, "rb"); fread(r1, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs4.f32", dir); f = fopen(path, "rb"); fread(r4, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs16.f32", dir); f = fopen(path, "rb"); fread(r16, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_imp_y0.f32", dir); f = fopen(path, "rb"); fread(y0, 4, 49, f); fclose(f);

    double res[1024] = {0};
    double sx2 = 0.0, sres2 = 0.0;
    for (int i = 48; i < 1024; i++) {
        double p = 0.0;
        for (int m = 0; m < 49; m++) p += (double)y0[m] * (double)x[i - m];
        res[i] = (double)r1[i] - p;
        sres2 += res[i] * res[i];
        sx2 += (double)x[i] * x[i];
    }
    printf("Raw res rms (i=48..1023) = %.4e\n", sqrt(sres2 / 976.0));
    printf("Cross-correlation of res with x[i-m] (delta_g[m]):\n");
    double max_dg = 0.0; int max_m = -1;
    for (int m = 0; m < 56; m++) {
        double num = 0.0, den = 0.0;
        for (int i = 56; i < 1024; i++) {
            num += res[i] * x[i - m];
            den += (double)x[i - m] * x[i - m];
        }
        double dg = num / den;
        if (fabs(dg) > max_dg) { max_dg = fabs(dg); max_m = m; }
        if (fabs(dg) > 1.5e-8)
            printf("  m=%2d: dg=%+.3e (y0=%.6f)\n", m, dg, m < 49 ? y0[m] : 0.0);
    }
    printf("Max |dg[m]| = %.3e at m=%d\n", max_dg, max_m);

    // Check mod 16 histogram of r4!=r1 and r16!=r1
    int h4[16] = {0}, h16[16] = {0};
    int max_u4 = 0, max_u16 = 0;
    for (int i = 24; i < 1024; i++) {
        int u4 = abs(ulp_diff(r4[i], r1[i]));
        int u16 = abs(ulp_diff(r16[i], r1[i]));
        if (u4) { h4[i % 16]++; if (u4 > max_u4) max_u4 = u4; }
        if (u16) { h16[i % 16]++; if (u16 > max_u16) max_u16 = u16; }
    }
    printf("max_ulp r4-r1 = %d, r16-r1 = %d\n", max_u4, max_u16);
    printf("r4!=r1  mod16:"); for (int r = 0; r < 16; r++) printf(" %2d", h4[r]); printf("\n");
    printf("r16!=r1 mod16:"); for (int r = 0; r < 16; r++) printf(" %2d", h16[r]); printf("\n");

    // Check how big r1[i] is at the worst ulp diff of r4-r1 and r16-r1
    for (int i = 24; i < 1024; i++) {
        int u4 = ulp_diff(r4[i], r1[i]);
        if (abs(u4) >= 10) printf("  large u4 at i=%d: r1=%+.6e r4=%+.6e u4=%+d diff=%+.2e\n", i, r1[i], r4[i], u4, r4[i]-r1[i]);
    }
    return 0;
}
