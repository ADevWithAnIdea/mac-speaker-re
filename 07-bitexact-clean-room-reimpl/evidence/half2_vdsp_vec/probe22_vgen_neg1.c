#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static void cr_vgen_neg1(const float *A, const float *B, float *C, size_t N) {
    if (N == 0) return;
    float start = *A;
    if (N == 1) { C[0] = start; return; }
    float step = (*B - start) / (float)(N - 1);
    size_t idx = 0, rem = N;
    float r = start;
    // Align (C - idx - 3) to 16 bytes -> stop when (((uintptr_t)(C - idx + 1)) & 15) == 0
    if (rem >= 4) {
        while (rem > 0 && ((((uintptr_t)(C - idx + 1)) & 15u) != 0)) {
            C[-(ptrdiff_t)idx] = r;
            r += step;
            idx++; rem--;
        }
    }
    if (rem >= 4) {
        float v0[4] = { fmaf(0.0f, step, r), fmaf(1.0f, step, r), fmaf(2.0f, step, r), fmaf(3.0f, step, r) };
        float s4 = 4.0f * step;
        if (rem >= 32) {
            float v[8][4];
            float s8 = 8.0f * step, s16 = 16.0f * step, s32 = 32.0f * step;
            for (int j = 0; j < 4; j++) {
                v[0][j] = v0[j]; v[1][j] = v[0][j] + s4;
                v[2][j] = v[0][j] + s8; v[3][j] = v[2][j] + s4;
            }
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 4; j++)
                    v[k + 4][j] = v[k][j] + s16;
            while (rem >= 32) {
                for (int k = 0; k < 8; k++)
                    for (int j = 0; j < 4; j++) {
                        C[-(ptrdiff_t)(idx + k*4 + j)] = v[k][j];
                        v[k][j] += s32;
                    }
                idx += 32; rem -= 32;
            }
            for (int j = 0; j < 4; j++) v0[j] = v[0][j];
        }
        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                C[-(ptrdiff_t)(idx + j)] = v0[j];
                v0[j] += s4;
            }
            idx += 4; rem -= 4;
        }
        r = v0[0];
    }
    while (rem > 0) {
        C[-(ptrdiff_t)idx] = r;
        r += step; idx++; rem--;
    }
}
int main(void) {
    float *oA = aligned_alloc(64, 4096 * 4);
    float *oC = aligned_alloc(64, 4096 * 4);
    float S = 1.0f, E = 0.501187265f;
    int diffs = 0;
    for (int off = 0; off < 4; off++) {
        for (int N = 0; N <= 200; N++) {
            vDSP_vgen(&S, &E, oA + 2048 + off, -1, N);
            cr_vgen_neg1(&S, &E, oC + 2048 + off, N);
            for (int i = 0; i < N; i++) {
                if (f2u(oA[2048 + off - i]) != f2u(oC[2048 + off - i])) {
                    if (diffs < 10) printf("DIFF off=%d N=%d i=%d a=%08x c=%08x\n", off, N, i, f2u(oA[2048+off-i]), f2u(oC[2048+off-i]));
                    diffs++; break;
                }
            }
        }
    }
    printf("vgen IC=-1 diffs (4 aligns x N=0..200): %d\n", diffs);
    return 0;
}
