#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static double ss_bs1_from1(float b0, float b1, float b2, float a1, float a2, float val) {
    float z1 = 1.0f - b0, z2 = b2 - a2, y = 1.0f;
    double acc = 0.0; int cnt = 0;
    for (int i = 0; i < 24576; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
        if (i >= 20480) { acc += y; cnt++; }
    }
    return acc / cnt;
}

static double ss_vdsp(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* Collect all (a1, a2) with sum=114 hitting err7 < 0.00010, then scan double box (+-0.5 ULP) on each! */
    float gs[7] = {0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double t1[7] = {0.71052778, 0.56140446, 0.50201265, 0.45196510, 0.31578436, 0.25100670, 0.10087647};
    double t4[7] = {0.71019378, 0.56411217, 0.50289422, 0.44797921, 0.31725482, 0.25216984, 0.10031872};
    double t8[7] = {0.71350830, 0.56712350, 0.50793962, 0.45333535, 0.31734941, 0.25420780, 0.10115176};
    float b0_nom = 1.7100e-6f;
    double ulp1 = ldexp(1.0, -23), ulp2 = ldexp(1.0, -24);
    float a1_start = -1.996050f;
    double best = 1e9;

    for (int da1 = 0; da1 < 1700; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        double e7 = 0;
        for (int k = 0; k < 7; k++) e7 += fabs(ss_bs1_from1(b0_nom, 2*b0_nom, b0_nom, a1, a2, gs[k]) - t1[k]);
        if (e7 > 0.00010) continue;

        /* Scan double fractional ULP box [-0.48, +0.48] in 11x11 grid! */
        for (int i1 = -5; i1 <= 5; i1++) {
            double a1d = (double)a1 + i1 * 0.095 * ulp1;
            for (int i2 = -5; i2 <= 5; i2++) {
                double a2d = (double)a2 + i2 * 0.095 * ulp2;
                double b0d = 0.25 * (1.0 + a1d + a2d);
                double cd[5] = {b0d, 2*b0d, b0d, a1d, a2d};
                double s8 = ss_vdsp(cd, 1.0f, 8, 12288);
                if (fabs(s8 - 1.01366052) > 0.00025) continue;
                double s4 = ss_vdsp(cd, 1.0f, 4, 12288);
                if (fabs(s4 - 1.00401331) > 0.00025) continue;
                double s8_6 = ss_vdsp(cd, gs[2], 8, 16384);
                double s8_7 = ss_vdsp(cd, gs[3], 8, 16384);
                double s8_10 = ss_vdsp(cd, gs[4], 8, 16384);
                double s7_1 = ss_vdsp(cd, 1.0f, 7, 16384);
                double err = e7 + fabs(s8-1.01366052) + fabs(s4-1.00401331) + fabs(s7_1-1.00371780)
                           + fabs(s8_6-t8[2]) + fabs(s8_7-t8[3]) + fabs(s8_10-t8[4]);
                if (err < best) {
                    best = err;
                    printf("BEST err=%.7f (e7=%.6f) | a1d=%.12f a2d=%.12f b0d=%.10e | 1:(%.7f,%.7f,%.7f) -6_8:%.7f -7_8:%.7f -10_8:%.7f\n",
                           err, e7, a1d, a2d, b0d, s4, s7_1, s8, s8_6, s8_7, s8_10);
                }
            }
        }
    }
    return 0;
}
