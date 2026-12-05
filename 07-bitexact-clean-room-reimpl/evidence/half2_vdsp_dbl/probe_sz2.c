#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t dbits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }

int main(void) {
    double signs[2] = { +0.0, -0.0 };
    for (int sa1 = 0; sa1 < 2; sa1++) {
        for (int sa2 = 0; sa2 < 2; sa2++) {
            double c[5] = { 1.0, 0.0, 0.0, signs[sa1], signs[sa2] };
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
            printf("a1=%c0 a2=%c0: ", sa1?'-':'+', sa2?'-':'+');
            for (int sy2 = 0; sy2 < 2; sy2++) {
                for (int sy1 = 0; sy1 < 2; sy1++) {
                    double D[4] = { -0.0, -0.0, signs[sy2], signs[sy1] };
                    double X[4] = { -0.0, -0.0, -0.0, -0.0 };
                    __attribute__((aligned(16))) double Y[4];
                    vDSP_biquadD(st, D, X, 1, Y, 1, 4);
                    printf("(y2=%c,y1=%c)->%c%c%c%c ",
                           sy2?'-':'+', sy1?'-':'+',
                           (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
                           (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
                }
            }
            printf("\n");
            vDSP_biquad_DestroySetupD(st);
        }
    }
    return 0;
}
