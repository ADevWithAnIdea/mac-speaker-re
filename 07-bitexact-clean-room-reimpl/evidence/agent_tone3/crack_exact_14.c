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

/* Measure exact peak slope (mode of |dy|*2^24) and max of bs=1 triangle wave */
static void meas_tri_exact(float b0, float b1, float b2, float a1, float a2, int *out_slope, double *out_max, double *out_min) {
    float z1 = 0.251f * (1.0f - b0), z2 = 0.251f * (b2 - a2);
    float y = 0.0f;
    for (int i = 0; i < 4500; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
    }
    double mn = 1e9, mx = -1e9;
    float prev = y;
    int hist[64] = {0};
    for (int i = 0; i < 12000; i++) {
        y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
        if (y < mn) mn = y;
        if (y > mx) mx = y;
        int d = (int)llround(fabs((double)y - (double)prev) * ldexp(1.0, 24));
        if (d >= 0 && d < 64) hist[d]++;
        prev = y;
    }
    int best_d = 0;
    for (int d = 1; d < 64; d++) if (hist[d] > hist[best_d]) best_d = d;
    *out_slope = best_d;
    *out_max = mx;
    *out_min = mn;
}

int main(void) {
    /* Scan EVERY float32 a1 from -1.996005 to -1.995945 (500 ULPs) with sum = 114 * 2^-24!
     * For each (a1, a2), scan b0 around 1.710e-6 (from 1.690e-6 to 1.730e-6 in 0.02% steps = 100 steps)
     * and check exact slope == 14 AND |max - 1.0040524| < 0.000015!
     */
    float a1_start = -1.996005f;
    int hits = 0;
    for (int da1 = 0; da1 < 550; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        /* First quick check at nominal b0 = 1.7100e-6 to see max! */
        int sl0; double mx0, mn0;
        float b0_0 = 1.7100e-6f;
        meas_tri_exact(b0_0, 2*b0_0, b0_0, a1, a2, &sl0, &mx0, &mn0);
        if (fabs(mx0 - 1.0040524) > 0.00005) continue;
        /* Now scan b0 finely from 1.690e-6 to 1.735e-6! */
        for (int ib = -100; ib <= 100; ib++) {
            float b0 = 1.7100e-6f * (1.0f + ib * 0.00015f);
            int sl; double mx, mn;
            meas_tri_exact(b0, 2*b0, b0, a1, a2, &sl, &mx, &mn);
            if (sl == 14 && fabs(mx - 1.0040524) < 0.000012) {
                /* Check bs1 at -7 dB (0.45196554) and bs4/bs8 at 1.0 (1.00401329, 1.01366052)! */
                double cf[5] = {b0, 2*b0, b0, a1, a2};
                double y7 = ss_vdsp_zero(cf, 0.44668359f, 1);
                if (fabs(y7 - 0.45196554) > 0.00008) continue;
                double s4 = ss_vdsp_zero(cf, 1.0f, 4);
                double s8 = ss_vdsp_zero(cf, 1.0f, 8);
                if (fabs(s4 - 1.00401329) < 0.0005 && fabs(s8 - 1.01366052) < 0.0005) {
                    hits++;
                    double y3 = ss_vdsp_zero(cf, 0.70794578f, 1);
                    double y5 = ss_vdsp_zero(cf, 0.56234133f, 1);
                    double y6 = ss_vdsp_zero(cf, 0.50118723f, 1);
                    double s8_6 = ss_vdsp_zero(cf, 0.50118723f, 8);
                    double s8_10 = ss_vdsp_zero(cf, 0.31622777f, 8);
                    printf("HIT #%d: a1=%.9f (0x%08x) a2=%.9f (0x%08x) b0=%.9e (0x%08x) | mx=%.8f | bs4=%.7f bs8=%.7f | -7:%.7f -3:%.7f -5:%.7f -6:%.7f -6_8:%.7f -10_8:%.7f\n",
                           hits, a1, *(uint32_t*)&a1, a2, *(uint32_t*)&a2, b0, *(uint32_t*)&b0,
                           mx, s4, s8, y7, y3, y5, y6, s8_6, s8_10);
                }
            }
        }
    }
    printf("Total hits: %d\n", hits);
    return 0;
}
