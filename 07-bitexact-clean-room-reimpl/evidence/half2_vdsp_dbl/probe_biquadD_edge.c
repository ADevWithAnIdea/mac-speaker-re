#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

int main(void) {
    // 1. Test a1 = 0, a2 = 0, b0 = 1, b1 = 0, b2 = 0 with -0.0 inputs and delays!
    double c[5] = { 1.0, 0.0, 0.0, 0.0, 0.0 };
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
    for (int N = 1; N <= 6; N++) {
        __attribute__((aligned(16))) double Y[8];
        double X[8], D[4] = {-0.0, -0.0, -0.0, -0.0};
        for (int i = 0; i < 8; i++) X[i] = -0.0;
        vDSP_biquadD(st, D, X, 1, Y, 1, (vDSP_Length)N);
        printf("All -0.0 (b0=1, rest=0) N=%d: Y=", N);
        for (int i = 0; i < N; i++) printf("%c ", (dbits(Y[i]) >> 63) ? '-' : '+');
        printf("D=");
        for (int i = 0; i < 4; i++) printf("%c ", (dbits(D[i]) >> 63) ? '-' : '+');
        printf("\n");
    }
    vDSP_biquad_DestroySetupD(st);

    // 2. Test a1 = -0.0, a2 = -0.0, b0 = -0.0, b1 = -0.0, b2 = -0.0
    double c2[5] = { -0.0, -0.0, -0.0, -0.0, -0.0 };
    st = vDSP_biquad_CreateSetupD(c2, 1);
    __attribute__((aligned(16))) double Y[8];
    double X[8] = {1,1,1,1,1,1,1,1}, D[4] = {1,1,1,1};
    vDSP_biquadD(st, D, X, 1, Y, 1, 4);
    printf("All coeffs -0.0, X=1, D=1, N=4: Y=");
    for (int i = 0; i < 4; i++) printf("%c ", (dbits(Y[i]) >> 63) ? '-' : '+');
    printf("\n");
    vDSP_biquad_DestroySetupD(st);

    // 3. Test CreateSetupD with M=0 or NULL
    vDSP_biquad_SetupD s0 = vDSP_biquad_CreateSetupD(c, 0);
    printf("CreateSetupD(c, 0) = %p\n", (void*)s0);
    if (s0) vDSP_biquad_DestroySetupD(s0);

    return 0;
}
