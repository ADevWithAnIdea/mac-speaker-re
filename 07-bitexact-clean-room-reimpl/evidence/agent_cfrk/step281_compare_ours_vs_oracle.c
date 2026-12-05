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

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.72e-20
};

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x[512], r1[512], r4[512], r16[512];
    snprintf(path, sizeof(path), "%s/os1_broad_in.f32", dir); FILE *f = fopen(path, "rb"); fread(x, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs1.f32", dir); f = fopen(path, "rb"); fread(r1, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs4.f32", dir); f = fopen(path, "rb"); fread(r4, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs16.f32", dir); f = fopen(path, "rb"); fread(r16, 4, 512, f); fclose(f);

    float hf[50] = {0}, he2[25] = {0}, ho2[25] = {0};
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) { he2[j] = 2.0f * hf[2*j]; ho2[j] = 2.0f * hf[2*j+1]; }

    float px[600] = {0}, ze[512], zo[512], pz[1200] = {0}, y[512];
    memcpy(px + 24, x, 512 * 4);
    for (int i = 0; i < 512; i++) {
        vDSP_conv(px + i, 1, he2 + 24, -1, ze + i, 1, 1, 25);
        vDSP_conv(px + i, 1, ho2 + 24, -1, zo + i, 1, 1, 25);
    }
    for (int i = 0; i < 512; i++) { pz[48 + 2*i] = ze[i]; pz[48 + 2*i + 1] = zo[i]; }
    for (int i = 0; i < 512; i++) vDSP_dotpr(pz + 2*i, 1, hf, 1, y + i, 49);

    for (int i = 0; i < 40; i++) {
        printf("  i=%2d: y_ours=%+.8e  r1=%+.8e  r1[i]-y[i]=%+.2e\n", i, y[i], r1[i], r1[i] - y[i]);
    }
    return 0;
}
