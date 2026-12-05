#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    float *oA = aligned_alloc(64, 4096 * 4);
    float *oB = aligned_alloc(64, 4096 * 4);
    float S = 1.0f, E = 0.501187265f;
    // Test IC = -1 vs reversed vDSP_vgen(E, S, C - (N-1), +1, N) and vs scalar acc
    for (int N = 2; N <= 64; N = (N < 16 ? N + 1 : N + 16)) {
        vDSP_vgen(&S, &E, oA + 2048, -1, N);
        vDSP_vgen(&E, &S, oB + 2048 - (N - 1), 1, N);
        int d_rev = 0, d_acc = 0;
        float step = (E - S) / (float)(N - 1);
        float r = S;
        for (int i = 0; i < N; i++) {
            if (f2u(oA[2048 - i]) != f2u(oB[2048 - i])) d_rev++;
            if (f2u(oA[2048 - i]) != f2u(r)) d_acc++;
            r += step;
        }
        printf("IC=-1 N=%2d: d_rev=%d d_acc=%d\n", N, d_rev, d_acc);
    }
    // Also test IC = -2 and IC = 3 at N=16
    int sts[] = {-2, 3};
    for (int si = 0; si < 2; si++) {
        int st = sts[si];
        vDSP_vgen(&S, &E, oA + 2048, st, 16);
        float step = (E - S) / 15.0f;
        float r = S;
        int d_acc = 0, d_v4 = 0;
        float v4[4] = {S, S+step, S+2*step, S+3*step};
        for (int i = 0; i < 16; i++) {
            if (f2u(oA[2048 + i*st]) != f2u(r)) d_acc++;
            if (f2u(oA[2048 + i*st]) != f2u(v4[i&3])) d_v4++;
            r += step;
            if ((i & 3) == 3) for (int j=0;j<4;j++) v4[j] += 4.0f*step;
        }
        printf("IC=%+d N=16: d_acc=%d d_v4=%d\n", st, d_acc, d_v4);
    }
    return 0;
}
