#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    float *in0 = aligned_alloc(64, 64 * 4);
    float *in1 = aligned_alloc(64, 64 * 4);
    float *o0 = aligned_alloc(64, 64 * 4);
    float *o1 = aligned_alloc(64, 64 * 4);
    for (int i = 0; i < 64; i++) { in0[i] = 1.0f; in1[i] = 1.0f; o0[i] = 0.0f; o1[i] = 0.0f; }

    // 1. vgen with S=-0.0f, E=-0.0f for N=1..8
    printf("=== 1. vgen (-0.0, -0.0) ===\n");
    float S = -0.0f, E = -0.0f;
    for (int N = 1; N <= 8; N++) {
        vDSP_vgen(&S, &E, o0, 1, (vDSP_Length)N);
        printf("  N=%d: ", N);
        for (int i = 0; i < N; i++) printf("%08x ", f2u(o0[i]));
        printf("\n");
    }

    // 2. vrampmul2 & vrampmuladd2 with S=-0.0f, B=+0.0f for N=0..6
    printf("\n=== 2. vrampmul2 / vrampmuladd2 (S=-0.0, B=+0.0) ===\n");
    float B = 0.0f;
    for (int N = 0; N <= 6; N++) {
        float s1 = -0.0f, s2 = -0.0f;
        vDSP_vrampmul2(in0, in1, 1, &s1, &B, o0, o1, 1, (vDSP_Length)N);
        printf("  m2  N=%d *Start=%08x out: ", N, f2u(s1));
        for (int i = 0; i < N; i++) printf("%08x ", f2u(o0[i]));
        printf("\n");

        memset(o0, 0, 64*4); memset(o1, 0, 64*4);
        vDSP_vrampmuladd2(in0, in1, 1, &s2, &B, o0, o1, 1, (vDSP_Length)N);
        printf("  ma2 N=%d *Start=%08x out: ", N, f2u(s2));
        for (int i = 0; i < N; i++) printf("%08x ", f2u(o0[i]));
        printf("\n");
    }

    // Also test vrampmul2 / vrampmuladd2 N=0 with S=-0.0, B=1.0 and S=1.0, B=1.0
    for (int t = 0; t < 2; t++) {
        float s1 = (t == 0) ? -0.0f : 1.0f;
        float s2 = s1;
        float B1 = 1.0f;
        vDSP_vrampmul2(in0, in1, 1, &s1, &B1, o0, o1, 1, 0);
        vDSP_vrampmuladd2(in0, in1, 1, &s2, &B1, o0, o1, 1, 0);
        printf("  N=0 S=%08x B=1.0 -> m2 *S=%08x ma2 *S=%08x\n",
               (t==0 ? 0x80000000u : 0x3f800000u), f2u(s1), f2u(s2));
    }

    // 3. vDSP_sve N=24 cancellation check: does 16 meet 0 before 4?
    printf("\n=== 3. vDSP_sve N=24: (0,+M, t,-M) swallows in 0..23 ===\n");
    float *buf = aligned_alloc(64, 64 * 4);
    const float M = 67108864.0f;
    for (int t = 16; t < 24; t++) {
        printf("  (0,%2d) swallows: {", t);
        for (int c = 0; c < 24; c++) {
            if (c == 0 || c == t) continue;
            memset(buf, 0, 24 * 4);
            buf[0] = M; buf[t] = -M; buf[c] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 24);
            if (out == 0.0f) printf("%d ", c);
        }
        printf("}\n");
    }

    free(in0); free(in1); free(o0); free(o1); free(buf);
    return 0;
}
