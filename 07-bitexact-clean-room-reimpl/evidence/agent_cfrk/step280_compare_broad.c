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

    printf("First 35 samples of oracle r1, r4-r1 ulp, r16-r1 ulp:\n");
    for (int i = 0; i < 35; i++) {
        printf("  i=%2d: x=%+.6f r1=%+.8e (0x%08x) d4=%+d d16=%+d\n",
               i, x[i], r1[i], f2u(r1[i]), ulp_diff(r4[i], r1[i]), ulp_diff(r16[i], r1[i]));
    }
    return 0;
}
