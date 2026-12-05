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

static double ss_vdsp_from1(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in};
    float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = 1.0f;
    for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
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
    /* Scan EVERY float32 a1 from -1.995995 to -1.995950 (380 ULPs) with sum = 114*2^-24!
     * First filter ONLY on mx within +-0.000018 of 1.0040524 (at b0=1.710e-6),
     * then scan b0 from 1.700e-6 to 1.725e-6 in 0.01% steps (250 steps)!
     */
    float a1_start = -1.995995f;
    double best_err = 1e9;
    int hits = 0;
    for (int da1 = 0; da1 < 380; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        int sl0; double mx0;
        meas_tri_exact(1.710e-6f, 3.420e-6f, 1.710e-6f, a1, a2, &sl0, &mx0);
        if (fabs(mx0 - 1.0040524) > 0.000018) continue;
        /* Now scan b0 finely from 1.702e-6 to 1.722e-6! */
        for (int ib = -100; ib <= 100; ib++) {
            float b0 = 1.712e-6f * (1.0f + ib * 0.00006f);
            double y7 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.44668359f);
            if (fabs(y7 - 0.45196554) > 0.00006) continue;
            double y3 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.70794578f);
            if (fabs(y3 - 0.71052778) > 0.00006) continue;
            double y5 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.56234133f);
            if (fabs(y5 - 0.56140446) > 0.00006) continue;
            double y12 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.25118864f);
            if (fabs(y12 - 0.25100670) > 0.00006) continue;
            int sl; double mx;
            meas_tri_exact(b0, 2*b0, b0, a1, a2, &sl, &mx);
            if (sl != 14) continue;
            double cf[5] = {b0, 2*b0, b0, a1, a2};
            double s4 = ss_vdsp_from1(cf, 1.0f, 4);
            double s8 = ss_vdsp_from1(cf, 1.0f, 8);
            double err = fabs(y7-0.45196554)+fabs(y3-0.71052778)+fabs(y5-0.56140446)+fabs(y12-0.25100670)
                       + fabs(mx-1.0040524)+fabs(s4-1.00401329)+fabs(s8-1.01366052);
            if (err < best_err || err < 0.001) {
                if (err < best_err) best_err = err;
                hits++;
                printf("HIT #%2d err=%.7f | a1=%.9f a2=%.9f b0=%.9e | sl=%d mx=%.8f | y7=%.7f y3=%.7f y5=%.7f y12=%.7f | bs4=%.7f bs8=%.7f\n",
                       hits, err, a1, a2, b0, sl, mx, y7, y3, y5, y12, s4, s8);
            }
        }
    }
    printf("Total hits: %d (best_err=%.7f)\n", hits, best_err);
    return 0;
}
