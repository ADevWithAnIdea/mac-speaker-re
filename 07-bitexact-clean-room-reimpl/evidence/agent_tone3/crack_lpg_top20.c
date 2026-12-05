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

static double ss_vdsp(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in};
    float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

static void meas_tri_exact(float b0, float b1, float b2, float a1, float a2, int *out_slope, double *out_max) {
    float z1 = 0.251f * (1.0f - b0), z2 = 0.251f * (b2 - a2), y = 0.0f;
    for (int i = 0; i < 4500; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
    }
    double mx = -1e9; float prev = y; int hist[64] = {0};
    for (int i = 0; i < 12000; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
        if (y > mx) mx = y;
        int d = (int)llround(fabs((double)y - (double)prev) * ldexp(1.0, 24));
        if (d >= 0 && d < 64) hist[d]++;
        prev = y;
    }
    int best_d = 0;
    for (int d = 1; d < 64; d++) if (hist[d] > hist[best_d]) best_d = d;
    *out_slope = best_d; *out_max = mx;
}

int main(void) {
    float gs[7] = {0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double ora[7] = {0.71052778, 0.56140446, 0.50201265, 0.45196554, 0.31578436, 0.25100670, 0.10087647};
    float b0_nom = 1.709985440e-06f;

    /* 1. Print EVERY (a1, a2) in -1.99605 .. -1.99585 (sum=114) that gets err7 < 0.00010! */
    printf("=== All (a1, a2) with sum=114 hitting err7 < 0.00010 at b0=1.7100e-6 ===\n");
    float a1_start = -1.996050f;
    for (int da1 = 0; da1 < 1700; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        double err = 0;
        for (int k = 0; k < 7; k++) err += fabs(ss_bs1_from1(b0_nom, 2*b0_nom, b0_nom, a1, a2, gs[k]) - ora[k]);
        if (err < 0.00010) {
            int sl; double mx; meas_tri_exact(b0_nom, 2*b0_nom, b0_nom, a1, a2, &sl, &mx);
            double cf[5] = {b0_nom, 2*b0_nom, b0_nom, a1, a2};
            double s4 = ss_vdsp(cf, 1.0f, 4), s8 = ss_vdsp(cf, 1.0f, 8);
            /* Also test bilinear f64 coefficients matching this a1! */
            double K = tan(M_PI * 20.0 / 48000.0);
            double Q_est = K / (0.5 * (1.0 - (double)a2) / (1.0 - 0.5*(1.0 - (double)a2)));
            double d = 1.0 + K/Q_est + K*K;
            double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q_est+K*K)/d};
            double s4_64 = ss_vdsp(c64, 1.0f, 4), s8_64 = ss_vdsp(c64, 1.0f, 8);
            printf("  err7=%.7f | a1=%.9f a2=%.9f Q=%.5f | sl=%2d mx=%.8f | f32:(%.6f,%.6f) f64:(%.6f,%.6f)\n",
                   err, a1, a2, Q_est, sl, mx, s4, s8, s4_64, s8_64);
        }
    }
    return 0;
}
