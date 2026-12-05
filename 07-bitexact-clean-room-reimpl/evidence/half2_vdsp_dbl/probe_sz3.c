#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t dbits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }

int main(void) {
    double signs[2] = { +0.0, -0.0 };
    // Read exact sign bits of Y[0..3] with X=+0, y1=1, y2=+0 (and y1=+0, y2=1)
    for (int sa1 = 0; sa1 < 2; sa1++) {
        for (int sa2 = 0; sa2 < 2; sa2++) {
            double c[5] = { 1.0, 0.0, 0.0, signs[sa1], signs[sa2] };
            vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
            double X[4] = { +0.0, +0.0, +0.0, +0.0 };
            __attribute__((aligned(16))) double Y[4];
            double D1[4] = { +0.0, +0.0, +0.0, 1.0 };
            vDSP_biquadD(st, D1, X, 1, Y, 1, 4);
            printf("a1=%c0 a2=%c0 | y1=1: %c%c%c%c ", sa1?'-':'+', sa2?'-':'+',
                   (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
                   (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
            double D2[4] = { +0.0, +0.0, 1.0, +0.0 };
            vDSP_biquadD(st, D2, X, 1, Y, 1, 4);
            printf("| y2=1: %c%c%c%c ",
                   (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
                   (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
            // Also with X = -0, D = -0 and y1=1 (or -1) to see o0 vs e0 signs!
            double Xm[4] = { -0.0, -0.0, -0.0, -0.0 };
            double Dm1[4] = { -0.0, -0.0, -0.0, -0.0 };
            double cm[5] = { 1.0, 0.0, 0.0, -1.0, -1.0 };
            vDSP_biquad_SetupD stm = vDSP_biquad_CreateSetupD(cm, 1);
            vDSP_biquadD(stm, Dm1, Xm, 1, Y, 1, 4);
            if (sa1 == 0 && sa2 == 0) {
                printf("| a=-1,-1 all -0: %c%c%c%c",
                       (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
                       (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
            }
            vDSP_biquad_DestroySetupD(stm);
            printf("\n");
            vDSP_biquad_DestroySetupD(st);
        }
    }

    // ALSO check pure FIR (a1=a2=+0) with X=-0, D=-0 vs b1=-0, b2=-0!
    {
        double c[5] = { 1.0, 0.0, 0.0, 0.0, 0.0 };
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        double X[4] = { -0.0, -0.0, -0.0, -0.0 };
        double D[4] = { -0.0, -0.0, +0.0, +0.0 };
        __attribute__((aligned(16))) double Y[4];
        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        printf("b0=1, rest=+0, x=-0, y=+0 -> %c%c%c%c\n",
               (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
               (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
        vDSP_biquad_DestroySetupD(st);
    }
    // Check b0=1, b1=0, b2=0, a1=1, a2=1 with x=-0, y=+0 vs x=-0, y=-0!
    {
        double c[5] = { 1.0, 0.0, 0.0, 1.0, 1.0 };
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        double X[4] = { -0.0, -0.0, -0.0, -0.0 };
        double D[4] = { -0.0, -0.0, +0.0, +0.0 };
        __attribute__((aligned(16))) double Y[4];
        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        printf("b0=1, a1=1, a2=1, x=-0, y=+0 -> %c%c%c%c\n",
               (dbits(Y[0])>>63)?'-':'+', (dbits(Y[1])>>63)?'-':'+',
               (dbits(Y[2])>>63)?'-':'+', (dbits(Y[3])>>63)?'-':'+');
        vDSP_biquad_DestroySetupD(st);
    }
    return 0;
}
