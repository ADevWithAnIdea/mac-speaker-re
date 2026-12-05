#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float *ones = aligned_alloc(64, 2048 * sizeof(float));
    float *o0 = aligned_alloc(64, 2048 * sizeof(float));
    float *o1 = aligned_alloc(64, 2048 * sizeof(float));
    for (int i = 0; i < 2048; i++) ones[i] = 1.0f;

    // 1. Check vrampmuladd2 for all 16 (off0, off1) pairs with step = 2^-25, 2^-27, N=32
    printf("=== vrampmuladd2 all 16 (off0, off1) pairs, N=32, step=2^-25 ===\n");
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            float S = 1.0f, B = ldexpf(1.0f, -25), s = S;
            memset(o0, 0, 256*4); memset(o1, 0, 256*4);
            vDSP_vrampmuladd2(ones, ones, 1, &s, &B, o0 + a, o1 + b, 1, 32);
            printf("  (%d,%d) *S=%+2d: ", a, b, (int)(f2u(s)-0x3f800000u));
            for (int i = 0; i < 16; i++) {
                printf("%d", (int)(f2u(o0[a + i]) - 0x3f800000u));
                if ((i & 3) == 3) printf(" ");
            }
            printf("\n");
        }
    }

    // Also check vrampmuladd2 with (1,2) and step=2^-27 N=32
    printf("=== vrampmuladd2 (1,2) and (2,1) and (1,3) step=2^-27 N=32 ===\n");
    int pairs[][2] = {{0,0},{1,1},{1,2},{2,1},{1,3},{2,3},{3,1},{0,1},{1,0}};
    for (int p = 0; p < 9; p++) {
        int a = pairs[p][0], b = pairs[p][1];
        float S = 1.0f, B = ldexpf(1.0f, -27), s = S;
        memset(o0, 0, 256*4); memset(o1, 0, 256*4);
        vDSP_vrampmuladd2(ones, ones, 1, &s, &B, o0 + a, o1 + b, 1, 32);
        printf("  (%d,%d) *S=%+2d: ", a, b, (int)(f2u(s)-0x3f800000u));
        for (int i = 0; i < 32; i++) {
            printf("%d", (int)(f2u(o0[a + i]) - 0x3f800000u));
            if ((i & 3) == 3) printf(" ");
        }
        printf("\n");
    }

    // 2. Check stride=2 for vgen, vrampmul2, vrampmuladd2 with step=2^-25, 2^-26, 2^-27, 2^-28
    printf("\n=== STRIDE = 2 ===\n");
    // vgen stride=2, N=33
    for (int shift = 24; shift <= 28; shift++) {
        int N = 33;
        float S = 1.0f, E = 1.0f + ldexpf((float)(N - 1), -shift);
        if (E == S) continue;
        vDSP_vgen(&S, &E, o0, 2, (vDSP_Length)N);
        printf("  vgen st=2 N=33 2^-%d: ", shift);
        for (int i = 0; i < 20; i++) {
            printf("%d", (int)(f2u(o0[i * 2]) - 0x3f800000u));
            if ((i & 3) == 3) printf(" ");
        }
        printf(" last=%d\n", (int)(f2u(o0[32 * 2]) - 0x3f800000u));
    }
    // Check vgen st=2 N=5..10 vs fmaf(i, step, start) and start + i*step
    {
        float S = 1.0f, E = 0.501187265f;
        for (int N = 4; N <= 10; N++) {
            vDSP_vgen(&S, &E, o0, 2, (vDSP_Length)N);
            float step = (E - S) / (float)(N - 1);
            int dm = 0, df = 0, dv4 = 0;
            float v4[4] = {S, fmaf(1.0f,step,S), fmaf(2.0f,step,S), fmaf(3.0f,step,S)};
            float s4 = 4.0f * step;
            for (int i = 0; i < N; i++) {
                if (f2u(o0[i*2]) != f2u(S + (float)i * step)) dm++;
                if (f2u(o0[i*2]) != f2u(fmaf((float)i, step, S))) df++;
                if (f2u(o0[i*2]) != f2u(v4[i & 3])) dv4++;
                if ((i & 3) == 3) for (int j=0;j<4;j++) v4[j] += s4;
            }
            printf("  vgen st=2 N=%2d: d_mul=%d d_fma=%d d_v4=%d\n", N, dm, df, dv4);
        }
    }

    // vrampmul2 stride=2
    for (int shift = 25; shift <= 29; shift++) {
        float S = 1.0f, B = ldexpf(1.0f, -shift), s = S;
        vDSP_vrampmul2(ones, ones, 2, &s, &B, o0, o1, 2, 64);
        printf("  vrampmul2 st=2 N=64 2^-%d (*S=%+2d): ", shift, (int)(f2u(s)-0x3f800000u));
        for (int i = 0; i < 40; i++) {
            printf("%d", (int)(f2u(o0[i * 2]) - 0x3f800000u));
            if ((i & 3) == 3) printf(" ");
        }
        printf("\n");
    }

    // vrampmuladd2 stride=2
    for (int shift = 25; shift <= 29; shift++) {
        float S = 1.0f, B = ldexpf(1.0f, -shift), s = S;
        memset(o0, 0, 256*4); memset(o1, 0, 256*4);
        vDSP_vrampmuladd2(ones, ones, 2, &s, &B, o0, o1, 2, 64);
        printf("  vrampmuladd2 st=2 N=64 2^-%d (*S=%+2d): ", shift, (int)(f2u(s)-0x3f800000u));
        for (int i = 0; i < 40; i++) {
            printf("%d", (int)(f2u(o0[i * 2]) - 0x3f800000u));
            if ((i & 3) == 3) printf(" ");
        }
        printf("\n");
    }

    free(ones); free(o0); free(o1);
    return 0;
}
