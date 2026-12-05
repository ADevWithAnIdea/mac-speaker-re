#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include "vdsp_dbl.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t dbits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }

int main(void) {
    // Gem 1: convD P=1 strided with -0.0
    double A[8] = {-0.0, -0.0, -0.0, -0.0}, F[4] = {1.0, 1.0, 1.0, 1.0}, C[8] = {0};
    vDSP_convD(A, 2, F, 2, C, 2, 2, 1);
    printf("convD P=1 (2,2,2) -0.0: ref=0x%016llx\n", (unsigned long long)dbits(C[0]));

    // Gem 2: biquadD ci=0 N=8 all -0.0
    double c[5] = {1.0, 0.0, 0.0, 0.0, 0.0};
    vDSP_biquad_SetupD rst = vDSP_biquad_CreateSetupD(c, 1);
    cr_vDSP_biquad_SetupD gst = cr_vDSP_biquad_CreateSetupD(c, 1);
    double X[16]; for (int i = 0; i < 16; i++) X[i] = -0.0;
    double Dr[4] = {-0.0,-0.0,-0.0,-0.0}, Dg[4] = {-0.0,-0.0,-0.0,-0.0};
    __attribute__((aligned(16))) double Yr[16], Yg[16];
    vDSP_biquadD(rst, Dr, X, 1, Yr, 1, 8);
    cr_vDSP_biquadD(gst, Dg, X, 1, Yg, 1, 8);
    printf("biquadD N=8 -0.0:\n  ref Y: ");
    for (int i = 0; i < 8; i++) printf("%c ", (dbits(Yr[i])>>63)?'-':'+');
    printf(" D: ");
    for (int i = 0; i < 4; i++) printf("%c ", (dbits(Dr[i])>>63)?'-':'+');
    printf("\n  got Y: ");
    for (int i = 0; i < 8; i++) printf("%c ", (dbits(Yg[i])>>63)?'-':'+');
    printf(" D: ");
    for (int i = 0; i < 4; i++) printf("%c ", (dbits(Dg[i])>>63)?'-':'+');
    printf("\n");

    // Also test with c1[0] = -a1 = +0.0 (Wait: what if in SetupD, -0.0 is NOT produced when a1=0, OR fnms is used?!)
    // Test with a1 = 0, a2 = 0, D = {+0, +0, +0, +0}, X = {-0, -0, -0, -0}, N = 4!
    double Dr2[4] = {+0.0, +0.0, +0.0, +0.0};
    vDSP_biquadD(rst, Dr2, X, 1, Yr, 1, 4);
    printf("biquadD N=4 D=+0 X=-0 ref Y: ");
    for (int i = 0; i < 4; i++) printf("%c ", (dbits(Yr[i])>>63)?'-':'+');
    printf("\n");

    // Test with a1 = 0, a2 = 0, D = {+0, +0, +0, +0}, X = {-0, -0, -0, -0}, N = 1 (scalar)!
    double Dr3[4] = {+0.0, +0.0, +0.0, +0.0};
    vDSP_biquadD(rst, Dr3, X, 1, Yr, 1, 1);
    printf("biquadD N=1 D=+0 X=-0 ref Y: %c\n", (dbits(Yr[0])>>63)?'-':'+');

    vDSP_biquad_DestroySetupD(rst);
    cr_vDSP_biquad_DestroySetupD(gst);
    return 0;
}
