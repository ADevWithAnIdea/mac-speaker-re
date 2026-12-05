#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0xabcdef01u;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    double coeffs[20] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007,
        0.854080685463467, -1.708161370926934,  0.854080685463467, -1.682150615014474,  0.734172126839394,
        0.067455273889072,  0.134910547778144,  0.067455273889072, -1.142980502539901,  0.412801598096189,
        0.923456789123456, -1.456789123456789,  0.654321987654321, -1.321098765432109,  0.543210987654321
    };

    /* Test on M=1, N=4 across 4096 random inputs + states! */
    vDSP_biquad_Setup st1 = vDSP_biquad_CreateSetup(coeffs, 1);
    float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];
    float na1 = -(float)coeffs[3], na2 = -(float)coeffs[4];
    float a1 = (float)coeffs[3], a2 = (float)coeffs[4];

    int d_rec[4] = {0}, d_rec_sub[4] = {0}, d_rec_a1first[4] = {0}, d_rec_fma[4] = {0};
    for (int i = 0; i < 4096; i++) {
        float x[4] __attribute__((aligned(16))), y[4] __attribute__((aligned(16))), d[4];
        for (int k = 0; k < 4; k++) { x[k] = randf(); d[k] = randf(); }
        float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
        vDSP_biquad(st1, d, x, 1, y, 1, 4);

        float w[4];
        w[0] = (b1 * d1 + b2 * d0) + b0 * x[0];
        w[1] = (b1 * x[0] + b2 * d1) + b0 * x[1];
        w[2] = (b1 * x[1] + b2 * x[0]) + b0 * x[2];
        w[3] = (b1 * x[2] + b2 * x[1]) + b0 * x[3];

        /* Variant A: y[k] = (w[k] + (-a2)*y[k-2]) + (-a1)*y[k-1] */
        float ya[4], y1 = d3, y2 = d2;
        for (int k = 0; k < 4; k++) {
            ya[k] = (w[k] + na2 * y2) + na1 * y1;
            y2 = y1; y1 = ya[k];
            if (f2u(ya[k]) != f2u(y[k])) d_rec[k]++;
        }
        /* Variant B: y[k] = (w[k] - a2*y[k-2]) - a1*y[k-1] */
        float yb[4]; y1 = d3; y2 = d2;
        for (int k = 0; k < 4; k++) {
            yb[k] = (w[k] - a2 * y2) - a1 * y1;
            y2 = y1; y1 = yb[k];
            if (f2u(yb[k]) != f2u(y[k])) d_rec_sub[k]++;
        }
        /* Variant C: y[k] = (w[k] + (-a1)*y[k-1]) + (-a2)*y[k-2] */
        float yc[4]; y1 = d3; y2 = d2;
        for (int k = 0; k < 4; k++) {
            yc[k] = (w[k] + na1 * y1) + na2 * y2;
            y2 = y1; y1 = yc[k];
            if (f2u(yc[k]) != f2u(y[k])) d_rec_a1first[k]++;
        }
        /* Variant D: fmaf */
        float yd[4]; y1 = d3; y2 = d2;
        for (int k = 0; k < 4; k++) {
            yd[k] = fmaf(na1, y1, fmaf(na2, y2, w[k]));
            y2 = y1; y1 = yd[k];
            if (f2u(yd[k]) != f2u(y[k])) d_rec_fma[k]++;
        }
    }
    printf("M=1 N=4 (4096 trials):\n");
    printf("  (w + (-a2)*y2) + (-a1)*y1 : y0=%d y1=%d y2=%d y3=%d\n", d_rec[0], d_rec[1], d_rec[2], d_rec[3]);
    printf("  (w - a2*y2) - a1*y1       : y0=%d y1=%d y2=%d y3=%d\n", d_rec_sub[0], d_rec_sub[1], d_rec_sub[2], d_rec_sub[3]);
    printf("  (w + (-a1)*y1) + (-a2)*y2 : y0=%d y1=%d y2=%d y3=%d\n", d_rec_a1first[0], d_rec_a1first[1], d_rec_a1first[2], d_rec_a1first[3]);
    printf("  fmaf(-a1,y1,fmaf(-a2,y2,w)): y0=%d y1=%d y2=%d y3=%d\n", d_rec_fma[0], d_rec_fma[1], d_rec_fma[2], d_rec_fma[3]);

    vDSP_biquad_DestroySetup(st1);
    return 0;
}
