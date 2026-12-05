#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x13572468u;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    double coeffs[5] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007
    };
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);

    double a1 = coeffs[3], a2 = coeffs[4];
    float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];

    double hd[5];
    hd[0] = 1.0;
    hd[1] = -a1;
    hd[2] = -a1 * hd[1] - a2 * hd[0];
    hd[3] = -a1 * hd[2] - a2 * hd[1];
    hd[4] = -a1 * hd[3] - a2 * hd[2];
    float H[5], C1[4], C2[4];
    for (int k = 0; k < 5; k++) H[k] = (float)hd[k];
    for (int k = 0; k < 4; k++) { C1[k] = (float)hd[k + 1]; C2[k] = (float)(-a2 * hd[k]); }

    const int T = 2048;
    float xs[2048][4] __attribute__((aligned(16)));
    float ds[2048][4];
    float ys[2048][4] __attribute__((aligned(16)));
    float ws[2048][4];
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < 4; k++) { xs[i][k] = randf(); ds[i][k] = randf(); }
        float dtmp[4]; memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, xs[i], 1, ys[i], 1, 4);
        ws[i][0] = (b1 * ds[i][1] + b2 * ds[i][0]) + b0 * xs[i][0];
        ws[i][1] = (b1 * xs[i][0] + b2 * ds[i][1]) + b0 * xs[i][1];
        ws[i][2] = (b1 * xs[i][1] + b2 * xs[i][0]) + b0 * xs[i][2];
        ws[i][3] = (b1 * xs[i][2] + b2 * xs[i][1]) + b0 * xs[i][3];
    }

    /* 1. Test y[3] when y-1=y-2=0: (w3 + H2*w1) + (H1*w2 + H3*w0) */
    int d3_z = 0;
    for (int i = 0; i < T; i++) {
        float dtmp[4] = {ds[i][0], ds[i][1], 0, 0};
        float ytmp[4] __attribute__((aligned(16)));
        vDSP_biquad(st, dtmp, xs[i], 1, ytmp, 1, 4);
        float w0 = ws[i][0], w1 = ws[i][1], w2 = ws[i][2], w3 = ws[i][3];
        float pred = (w3 + H[2] * w1) + (H[1] * w2 + H[3] * w0);
        if (f2u(pred) != f2u(ytmp[3])) d3_z++;
    }
    printf("1. y[3] (y-1=y-2=0): (w3 + H2*w1) + (H1*w2 + H3*w0) diffs = %d / %d\n", d3_z, T);

    /* 2. Now test ALL binary trees for y[2] (5 terms) and y[3] (6 terms) with full y[-2], y[-1]!
     * Notice the natural vector additions:
     *   V0 = W                           = [w0,       w1,       w2,       w3]
     *   V1 = S1 * H1                     = [C1[0]*y1, H1*w0,    H1*w1,    H1*w2]
     *   V2 = S2 * K2                     = [C2[0]*y2, C1[1]*y1, H2*w0,    H2*w1]
     *   V3 = S3 * K3                     = [0,        C2[1]*y2, C1[2]*y1, H3*w0]
     *   V4 = [0, 0, C2[2]*y2, C1[3]*y1]
     *   V5 = [0, 0, 0,        C2[3]*y2]
     * Look! V0 + V2 gives:
     *   Lane 0: w0 + C2[0]*y2
     *   Lane 1: w1 + C1[1]*y1
     *   Lane 2: w2 + H2*w0
     *   Lane 3: w3 + H2*w1
     * And V1 + V3 gives:
     *   Lane 0: C1[0]*y1 + 0
     *   Lane 1: H1*w0    + C2[1]*y2
     *   Lane 2: H1*w1    + C1[2]*y1
     *   Lane 3: H1*w2    + H3*w0
     * And V4 + V5 (or added to V0+V2 and V1+V3!!):
     *   Let's test EVERY combination of combining V0, V1, V2, V3, V4, V5!
     */
    int dv[12][4];
    memset(dv, 0, sizeof(dv));
    for (int i = 0; i < T; i++) {
        float w0 = ws[i][0], w1 = ws[i][1], w2 = ws[i][2], w3 = ws[i][3];
        float ym2 = ds[i][2], ym1 = ds[i][3];
        float V0[4] = {w0, w1, w2, w3};
        float V1[4] = {C1[0]*ym1, H[1]*w0, H[1]*w1, H[1]*w2};
        float V2[4] = {C2[0]*ym2, C1[1]*ym1, H[2]*w0, H[2]*w1};
        float V3[4] = {0.0f, C2[1]*ym2, C1[2]*ym1, H[3]*w0};
        float V4[4] = {0.0f, 0.0f, C2[2]*ym2, C1[3]*ym1};
        float V5[4] = {0.0f, 0.0f, 0.0f, C2[3]*ym2};

        for (int k = 0; k < 4; k++) {
            uint32_t ref = f2u(ys[i][k]);
            /* 0: ((V0 + V2) + V4) + ((V1 + V3) + V5) */
            float r0 = ((V0[k] + V2[k]) + V4[k]) + ((V1[k] + V3[k]) + V5[k]);
            /* 1: ((V0 + V2) + (V1 + V3)) + (V4 + V5) */
            float r1 = ((V0[k] + V2[k]) + (V1[k] + V3[k])) + (V4[k] + V5[k]);
            /* 2: (((V0 + V2) + (V1 + V3)) + V4) + V5 */
            float r2 = (((V0[k] + V2[k]) + (V1[k] + V3[k])) + V4[k]) + V5[k];
            /* 3: (((V0 + V2) + (V1 + V3)) + V5) + V4 */
            float r3 = (((V0[k] + V2[k]) + (V1[k] + V3[k])) + V5[k]) + V4[k];
            /* 4: (V0 + (V2 + V4)) + (V1 + (V3 + V5)) */
            float r4 = (V0[k] + (V2[k] + V4[k])) + (V1[k] + (V3[k] + V5[k]));
            /* 5: (V0 + (V2 + V4)) + ((V1 + V3) + V5) */
            float r5 = (V0[k] + (V2[k] + V4[k])) + ((V1[k] + V3[k]) + V5[k]);
            /* 6: ((V0 + V2) + V4) + (V1 + (V3 + V5)) */
            float r6 = ((V0[k] + V2[k]) + V4[k]) + (V1[k] + (V3[k] + V5[k]));
            /* 7: ((V0 + V2) + (V4 + V5)) + (V1 + V3) */
            float r7 = ((V0[k] + V2[k]) + (V4[k] + V5[k])) + (V1[k] + V3[k]);
            /* 8: (V0 + V2) + ((V1 + V3) + (V4 + V5)) */
            float r8 = (V0[k] + V2[k]) + ((V1[k] + V3[k]) + (V4[k] + V5[k]));
            /* 9: ((V0 + V4) + V2) + ((V1 + V5) + V3) */
            float r9 = ((V0[k] + V4[k]) + V2[k]) + ((V1[k] + V5[k]) + V3[k]);
            /* 10: ((V2 + V4) + V0) + ((V3 + V5) + V1) (same as 4) -> try 2-step state! */
            /* 10: Even-odd with V4,V5 = [y-2,y-1]*state added FIRST:
             *     Wait: what if it's (V0 + V2) + (V1 + V3) where V0 ALREADY had C1*ym1 + C2*ym2? No, y[0] had (w0+C2y2)+C1y1!
             *     Test: V02 = V0 + V2; V13 = V1 + V3; V024 = V02 + V4; ... already covered!
             *     What about: (V2 + V4) + V0? Same as 4!
             *     What about: ((V0 + V2) + V5) + ((V1 + V3) + V4)? */
            float r10 = ((V0[k] + V2[k]) + V5[k]) + ((V1[k] + V3[k]) + V4[k]);
            /* 11: (((V0 + V2) + V4) + V5) + (V1 + V3) */
            float r11 = (((V0[k] + V2[k]) + V4[k]) + V5[k]) + (V1[k] + V3[k]);

            if (f2u(r0) != ref) dv[0][k]++;
            if (f2u(r1) != ref) dv[1][k]++;
            if (f2u(r2) != ref) dv[2][k]++;
            if (f2u(r3) != ref) dv[3][k]++;
            if (f2u(r4) != ref) dv[4][k]++;
            if (f2u(r5) != ref) dv[5][k]++;
            if (f2u(r6) != ref) dv[6][k]++;
            if (f2u(r7) != ref) dv[7][k]++;
            if (f2u(r8) != ref) dv[8][k]++;
            if (f2u(r9) != ref) dv[9][k]++;
            if (f2u(r10) != ref) dv[10][k]++;
            if (f2u(r11) != ref) dv[11][k]++;
        }
    }
    printf("\n2. Vector tree test across all 4 lanes (N=%d):\n", T);
    for (int m = 0; m < 12; m++) {
        printf("  mode %2d: y0=%4d  y1=%4d  y2=%4d  y3=%4d\n", m, dv[m][0], dv[m][1], dv[m][2], dv[m][3]);
    }

    vDSP_biquad_DestroySetup(st);
    return 0;
}
