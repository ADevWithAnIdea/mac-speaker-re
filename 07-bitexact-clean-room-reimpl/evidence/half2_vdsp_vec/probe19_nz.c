#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    float in_pos[8] = {1,1,1,1,1,1,1,1};
    float in_neg[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    float o0[16], o1[16];
    float B = 0.0f;
    for (int N = 1; N <= 5; N++) {
        float s1 = -0.0f, s2 = -0.0f;
        vDSP_vrampmul2(in_pos, in_pos, 1, &s1, &B, o0, o1, 1, N);
        printf("m2 pos N=%d *S=%08x o0[0]=%08x\n", N, f2u(s1), f2u(o0[0]));
        vDSP_vrampmul2(in_neg, in_neg, 1, &s2, &B, o0, o1, 1, N);
        printf("m2 neg N=%d *S=%08x o0[0]=%08x\n", N, f2u(s2), f2u(o0[0]));
    }
    float S = -0.0f, E = -0.0f;
    for (int st = 1; st <= 2; st++) {
        for (int off = 0; off < 4; off++) {
            vDSP_vgen(&S, &E, o0 + off, st, 8);
            printf("vgen st=%d off=%d N=8: ", st, off);
            for (int i = 0; i < 8; i++) printf("%08x ", f2u(o0[off + i*st]));
            printf("\n");
        }
    }
    return 0;
}
