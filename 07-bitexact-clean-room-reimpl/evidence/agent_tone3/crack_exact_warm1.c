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

/* Exact scalar bs=1 starting from exact G=1.0 steady state (z1 = 1-b0, z2 = b2-a2) */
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
    /* First test y7 from 1.0 across Q = 0.640..0.656 at fc=20.0 Hz! */
    printf("=== Testing ss_bs1_from1 at g=-7dB (ora 0.45196554) and g=-12dB (ora 0.25100670) ===\n");
    for (int iq = 640; iq <= 656; iq++) {
        double Q = iq * 0.001, K = tan(M_PI*20.0/48000.0), d = 1 + K/Q + K*K;
        float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/Q+K*K)/d);
        double y7 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.44668359f);
        double y12 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.25118864f);
        double y3 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.70794578f);
        int sl; double mx; meas_tri_exact(b0, 2*b0, b0, a1, a2, &sl, &mx);
        printf("  Q=%.3f sum=%d | y3=%.7f y7=%.7f y12=%.7f | sl=%2d mx=%.8f\n",
               Q, (int)llround((1+(double)a1+(double)a2)*ldexp(1.0,24)), y3, y7, y12, sl, mx);
    }

    /* Now scan EVERY float32 a1 from -1.996005 to -1.995920 (700 ULPs) with sum = 114*2^-24,
     * and scan b0 in [1.695e-6, 1.725e-6] (step 0.005%) checking ALL 8 bs=1 values from 1.0!
     */
    printf("\n=== Scanning ALL (a1, a2, b0) matching bs1 (-7, -12, -3, -5, -6, -10, -20) + tri(sl=14, mx=1.0040524) ===\n");
    float a1_start = -1.996005f;
    int hits = 0;
    for (int da1 = 0; da1 < 750; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        float b0_0 = 1.7100e-6f;
        double y7_0 = ss_bs1_from1(b0_0, 2*b0_0, b0_0, a1, a2, 0.44668359f);
        if (fabs(y7_0 - 0.45196554) > 0.00015) continue;
        int sl; double mx;
        meas_tri_exact(b0_0, 2*b0_0, b0_0, a1, a2, &sl, &mx);
        if (fabs(mx - 1.0040524) > 0.000015) continue;
        /* Fine scan b0 around 1.7100e-6! */
        for (int ib = -60; ib <= 60; ib++) {
            float b0 = b0_0 * (1.0f + ib * 0.0001f);
            double y7 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.44668359f);
            if (fabs(y7 - 0.45196554) > 0.000025) continue;
            double y12 = ss_bs1_from1(b0, 2*b0, b0, a1, a2, 0.25118864f);
            if (fabs(y12 - 0.25100670) > 0.000025) continue;
            meas_tri_exact(b0, 2*b0, b0, a1, a2, &sl, &mx);
            if (sl != 14 || fabs(mx - 1.0040524) > 0.000006) continue;
            double cf[5] = {b0, 2*b0, b0, a1, a2};
            double s4 = ss_vdsp_from1(cf, 1.0f, 4);
            double s8 = ss_vdsp_from1(cf, 1.0f, 8);
            if (fabs(s4 - 1.00401329) < 0.0005 && fabs(s8 - 1.01366052) < 0.0005) {
                hits++;
                printf("EXACT HIT #%d: a1=%.9f (0x%08x) a2=%.9f (0x%08x) b0=%.9e (0x%08x) | sl=%d mx=%.8f | y7=%.7f y12=%.7f bs4=%.7f bs8=%.7f\n",
                       hits, a1, *(uint32_t*)&a1, a2, *(uint32_t*)&a2, b0, *(uint32_t*)&b0, sl, mx, y7, y12, s4, s8);
            }
        }
    }
    printf("Total hits: %d\n", hits);
    return 0;
}
