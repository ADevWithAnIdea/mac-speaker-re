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

static double ss_vdsp_zero(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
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

/* Measure triangle wave (slope in units of 2^-24, max, min) when returning from 0.25118864 -> 1.0 at bs=1! */
static void meas_tri(float b0, float b1, float b2, float a1, float a2, double *out_slope, double *out_max, double *out_min) {
    float z1 = 0.251f * (1.0f - b0), z2 = 0.251f * (b2 - a2);
    float y = 0.0f;
    for (int i = 0; i < 4500; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
    }
    double mn = 1e9, mx = -1e9;
    float prev = y;
    double sum_abs_dy = 0.0;
    int cnt = 0;
    for (int i = 0; i < 12000; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
        if (y < mn) mn = y;
        if (y > mx) mx = y;
        if (i >= 1000 && i < 11000) { sum_abs_dy += fabs((double)y - (double)prev); cnt++; }
        prev = y;
    }
    *out_slope = (sum_abs_dy / cnt) * ldexp(1.0, 24);
    *out_max = mx;
    *out_min = mn;
}

int main(void) {
    /* First see how slope and max depend on Q at fc=20.0 Hz! */
    printf("=== Analytical bilinear (f32-cast) fc=20.0 Hz, Q=0.630..0.670 ===\n");
    for (int iq = 630; iq <= 670; iq++) {
        double Q = iq * 0.001;
        double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/Q + K*K;
        float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/Q+K*K)/d);
        double sl, mx, mn;
        meas_tri(b0, 2*b0, b0, a1, a2, &sl, &mx, &mn);
        int s_ulp = (int)llround((1.0 + (double)a1 + (double)a2) * ldexp(1.0, 24));
        if (fabs(sl - 14.0) < 2.5 || iq % 5 == 0) {
            printf("  Q=%.3f sum=%d a1=%.8f a2=%.8f b0=%.8e | slope=%6.2f*2^-24 max=%.8f min=%.8f\n",
                   Q, s_ulp, a1, a2, b0, sl, mx, mn);
        }
    }

    /* Now scan ALL (a1, a2) with sum = 114 * 2^-24 (and 113, 115) around Q=0.630..0.670!
     * Remember: why is slope = +-14 * 2^-24?!
     * Look at the recurrence when y > 1.0 (ULP(y) = 2^-23):
     *   z1 + z2 + (b0+b1+b2)*1 - (a1+a2)*y ... wait!
     * Let's test! */
    printf("\n=== Scanning Q=0.635..0.665 (step 0.0002), fc=19.8..20.2 (step 0.02) for slope~14 & max~1.0040524 ===\n");
    for (int ifc = 1980; ifc <= 2020; ifc += 2) {
        double fc = ifc * 0.01;
        for (int iq = 6350; iq <= 6650; iq += 2) {
            double Q = iq * 0.0001;
            double K = tan(M_PI * fc / 48000.0), d = 1.0 + K/Q + K*K;
            float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/Q+K*K)/d);
            double sl, mx, mn;
            meas_tri(b0, 2*b0, b0, a1, a2, &sl, &mx, &mn);
            if (fabs(sl - 14.0) < 0.3 && fabs(mx - 1.0040524) < 0.0001) {
                double cf[5] = {b0, 2*b0, b0, a1, a2};
                double s4 = ss_vdsp_zero(cf, 1.0f, 4);
                double s8 = ss_vdsp_zero(cf, 1.0f, 8);
                double s1_7 = ss_vdsp_zero(cf, 0.44668359f, 1);
                if (fabs(s8 - 1.01366052) < 0.001) {
                    printf("  MATCH! fc=%.2f Q=%.4f b0=%.9e a1=%.9f a2=%.9f | sl=%.2f mx=%.8f | bs4=%.7f bs8=%.7f -7_1=%.7f\n",
                           fc, Q, b0, a1, a2, sl, mx, s4, s8, s1_7);
                }
            }
        }
    }
    return 0;
}
