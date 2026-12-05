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

static float ss_bs1_zero(float b0, float b1, float b2, float a1, float a2, float val) {
    float z1 = 0.0f, z2 = 0.0f, y = 0.0f;
    for (int i = 0; i < 24576; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
    }
    return y;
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

int main(void) {
    /* First test the exact 8 gains with warm0 on Q=0.642 20Hz */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0c = (float)(K*K/d), a1c = (float)(2*(K*K-1)/d), a2c = (float)((1-K/0.642+K*K)/d);

    /* Scan da1 in -15..+15, sum in {113,114,115}*2^-24, and b0 in -0.5%..+0.5% step 0.005%! */
    float gs[8] = {1.0f, 0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double t1[8] = {1.00000000, 0.71052778, 0.56140446, 0.50201265, 0.45196554, 0.31578436, 0.25100670, 0.10087647};
    double t4[8] = {1.00401329, 0.71019378, 0.56411217, 0.50289422, 0.44797921, 0.31725482, 0.25216984, 0.10031872};
    double t8[8] = {1.01366052, 0.71350830, 0.56712350, 0.50793962, 0.45333568, 0.31734941, 0.25420780, 0.10115176};

    double best_err = 1e9;
    float best_b0=0, best_a1=0, best_a2=0;
    for (int da1 = -25; da1 <= 25; da1++) {
        float a1 = step_ulp(a1c, da1);
        for (int s_ulp = 113; s_ulp <= 115; s_ulp++) {
            float a2 = (float)(-1.0 - (double)a1 + s_ulp * ldexp(1.0, -24));
            if (fabs((1.0 + (double)a1 + (double)a2) - s_ulp * ldexp(1.0, -24)) > 1e-12) continue;
            /* Check bs=1 at -7 dB first (varies strongly with a1, a2, b0!) */
            for (int ib = -100; ib <= 100; ib++) {
                float b0 = b0c * (1.0f + ib * 0.00005f); /* 0.005% steps, +-0.5% */
                float b1 = 2.0f * b0, b2 = b0;
                float y7 = ss_bs1_zero(b0, b1, b2, a1, a2, gs[4]);
                if (fabs(y7 - t1[4]) > 0.00005) continue;
                float y3 = ss_bs1_zero(b0, b1, b2, a1, a2, gs[1]);
                if (fabs(y3 - t1[1]) > 0.00005) continue;
                float y5 = ss_bs1_zero(b0, b1, b2, a1, a2, gs[2]);
                if (fabs(y5 - t1[2]) > 0.00005) continue;
                float y6 = ss_bs1_zero(b0, b1, b2, a1, a2, gs[3]);
                if (fabs(y6 - t1[3]) > 0.00005) continue;
                float y12 = ss_bs1_zero(b0, b1, b2, a1, a2, gs[6]);
                if (fabs(y12 - t1[6]) > 0.00005) continue;
                /* Full 24-point check with native vDSP_biquadm! */
                double cf[5] = {b0, b1, b2, a1, a2};
                double err = 0.0;
                for (int k = 0; k < 8; k++) {
                    double s1 = ss_vdsp_zero(cf, gs[k], 1);
                    double s4 = ss_vdsp_zero(cf, gs[k], 4);
                    double s8 = ss_vdsp_zero(cf, gs[k], 8);
                    if (k > 0) err += fabs(s1 - t1[k]);
                    err += fabs(s4 - t4[k]) + fabs(s8 - t8[k]);
                }
                if (err < best_err) {
                    best_err = err; best_b0 = b0; best_a1 = a1; best_a2 = a2;
                    printf("NEW BEST err23=%.7f | b0=%.9e (0x%08x) a1=%.9f (0x%08x) a2=%.9f (0x%08x) sum=%d*2^-24\n",
                           err, b0, *(uint32_t*)&b0, a1, *(uint32_t*)&a1, a2, *(uint32_t*)&a2, s_ulp);
                }
            }
        }
    }
    if (best_err < 1e8) {
        printf("\nDetailed comparison for BEST (b0=%.9e, a1=%.9f, a2=%.9f):\n", best_b0, best_a1, best_a2);
        double cf[5] = {best_b0, 2*best_b0, best_b0, best_a1, best_a2};
        for (int k = 0; k < 8; k++) {
            printf("  g=%.5f: fit=(%.7f,%.7f,%.7f) vs ora=(%.7f,%.7f,%.7f)\n",
                   gs[k], ss_vdsp_zero(cf,gs[k],1), ss_vdsp_zero(cf,gs[k],4), ss_vdsp_zero(cf,gs[k],8),
                   t1[k], t4[k], t8[k]);
        }
    }
    return 0;
}
