#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "/Users/user/gravity/audio_investigation/bitexact_reimpl/primitives/vdsp_vec.h"
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    float *oA = aligned_alloc(64, 4096 * 4);
    float *oC = aligned_alloc(64, 4096 * 4);
    float *in0 = aligned_alloc(64, 4096 * 4);
    float *in1 = aligned_alloc(64, 4096 * 4);
    float *a1 = aligned_alloc(64, 4096 * 4);
    float *c1 = aligned_alloc(64, 4096 * 4);
    for (int i = 0; i < 4096; i++) { in0[i] = (i & 1) ? -1.5f : 1.5f; in1[i] = 2.0f; }

    // 1. Check vgen failures on pi=6 (-0.0, -0.0) and pi=0..7 across off=0..3 and st=1,2,-1
    float S = -0.0f, E = -0.0f;
    for (int off = 0; off < 4; off++) {
        for (int N = 1; N <= 10; N++) {
            vDSP_vgen(&S, &E, oA + off, 1, N);
            cr_vDSP_vgen(&S, &E, oC + off, 1, N);
            if (memcmp(oA + off, oC + off, N * 4) != 0) {
                printf("vgen DIFF off=%d N=%d: apple[0]=%08x cr[0]=%08x\n", off, N, f2u(oA[off]), f2u(oC[off]));
            }
        }
    }
    // Check vgen st=2 and st=-1 on pi=0 (1.0 -> 0.501187265)
    float S0 = 1.0f, E0 = 0.501187265f;
    vDSP_vgen(&S0, &E0, oA + 2048, -1, 16);
    cr_vDSP_vgen(&S0, &E0, oC + 2048, -1, 16);
    for (int i = 0; i < 16; i++) {
        if (f2u(oA[2048 - i]) != f2u(oC[2048 - i])) {
            printf("vgen st=-1 N=16 i=%d: apple=%08x cr=%08x\n", i, f2u(oA[2048 - i]), f2u(oC[2048 - i]));
            break;
        }
    }

    // 2. Check vrampmul2 on pi=7 (-0.0, +0.0) for o0=0..3, N=1..8
    float B = 0.0f;
    for (int off = 0; off < 4; off++) {
        for (int N = 1; N <= 6; N++) {
            float sa = -0.0f, sc = -0.0f;
            vDSP_vrampmul2(in0 + off, in1, 1, &sa, &B, oA + off, a1, 1, N);
            cr_vDSP_vrampmul2(in0 + off, in1, 1, &sc, &B, oC + off, c1, 1, N);
            if (f2u(sa) != f2u(sc) || memcmp(oA + off, oC + off, N*4) != 0 || memcmp(a1, c1, N*4) != 0) {
                printf("m2 DIFF off=%d N=%d: sa=%08x sc=%08x a0[0]=%08x c0[0]=%08x a1[0]=%08x c1[0]=%08x\n",
                       off, N, f2u(sa), f2u(sc), f2u(oA[off]), f2u(oC[off]), f2u(a1[0]), f2u(c1[0]));
            }
        }
    }
    return 0;
}
