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

static float ss_bs1(float b0, float b1, float b2, float a1, float a2, float val, float init_g) {
    float z1 = init_g * (1.0f - b0), z2 = init_g * (b2 - a2);
    float y = init_g;
    for (int i = 0; i < 6000; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
    }
    return y;
}

static double ss_biquadm(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
    int nblk = n_samp / bs;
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
    /* First test our current Q=0.642, 20Hz on ALL 8 gains at bs=1,4,8! */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0_cur = (float)(K*K/d), a1_cur = (float)(2*(K*K-1)/d), a2_cur = (float)((1-K/0.642+K*K)/d);
    printf("Current Q=0.642 20Hz: b0=%.9e a1=%.9f a2=%.9f\n", b0_cur, a1_cur, a2_cur);
    float gs[8] = {1.0f, 0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double t1[8] = {1.00000000, 0.71052778, 0.56140446, 0.50201265, 0.45196554, 0.31578436, 0.25100670, 0.10087647};
    double t4[8] = {1.00401329, 0.71019378, 0.56411217, 0.50289422, 0.44797921, 0.31725482, 0.25216984, 0.10031872};
    double t8[8] = {1.01366052, 0.71350830, 0.56712350, 0.50793962, 0.45333568, 0.31734941, 0.25420780, 0.10115176};
    double cc[5] = {b0_cur, 2*b0_cur, b0_cur, a1_cur, a2_cur};
    for (int k = 0; k < 8; k++) {
        printf("  g=%.5f: cur=(%.7f,%.7f,%.7f) vs ora=(%.7f,%.7f,%.7f)\n",
               gs[k], ss_bs1(b0_cur,2*b0_cur,b0_cur,a1_cur,a2_cur,gs[k],1.0f),
               ss_biquadm(cc,gs[k],4,16384), ss_biquadm(cc,gs[k],8,16384),
               t1[k], t4[k], t8[k]);
    }

    /* Fast scan around a1=-1.995924, a2=0.995931 (wide +-80 ULPs on a1, +-160 on a2, keeping 1+a1+a2 in [6.4e-6, 7.4e-6] and b0 within +-3% of (1+a1+a2)/4)! */
    printf("\nFast lattice scan...\n");
    float a1_0 = -1.9959242f, a2_0 = 0.99593105f;
    int checked = 0, hits = 0;
    for (int da1 = -120; da1 <= 120; da1++) {
        float a1 = step_ulp(a1_0, da1);
        /* 1 + a1 + a2 = sum in [6.4e-6, 7.3e-6] => a2 in [-1-a1+6.4e-6, -1-a1+7.3e-6] */
        float a2_lo = (float)(-1.0 - (double)a1 + 6.4e-6);
        float a2_hi = (float)(-1.0 - (double)a1 + 7.3e-6);
        for (float a2 = a2_lo; a2 <= a2_hi; a2 = step_ulp(a2, 1)) {
            double sum = 1.0 + (double)a1 + (double)a2;
            float b0_c = (float)(0.25 * sum);
            /* Only b0 within +-2% of sum/4 (i.e. +-40000 ULPs? No! Wait: ULP(1.7e-6) is 1.13e-13!!
             * WAIT A SECOND!! ULP of b0 at 1.7e-6 is 1.13e-13, NOT 1e-8!!
             * 1% of 1.7e-6 is 150,000 ULPs!! Haha! Step b0 by 1e-9 first, or check if b0 is insensitive at 1e-11! */
            for (int ib = -20; ib <= 20; ib++) {
                float b0 = b0_c * (1.0f + ib * 0.001f);
                float b1 = 2.0f * b0, b2 = b0;
                checked++;
                float y7 = ss_bs1(b0, b1, b2, a1, a2, 0.44668359f, 1.0f);
                if (fabsf(y7 - 0.45196554f) > 0.002f) continue;
                float y5 = ss_bs1(b0, b1, b2, a1, a2, 0.56234133f, 1.0f);
                if (fabsf(y5 - 0.56140446f) > 0.002f) continue;
                float y20 = ss_bs1(b0, b1, b2, a1, a2, 0.10000000f, 1.0f);
                if (fabsf(y20 - 0.10087647f) > 0.001f) continue;
                float y3 = ss_bs1(b0, b1, b2, a1, a2, 0.70794578f, 1.0f);
                if (fabsf(y3 - 0.71052778f) > 0.002f) continue;
                double cf[5] = {b0, b1, b2, a1, a2};
                double s8_1 = ss_biquadm(cf, 1.0f, 8, 16384);
                double s4_1 = ss_biquadm(cf, 1.0f, 4, 16384);
                if (fabs(s8_1 - 1.01366052) < 0.001 && fabs(s4_1 - 1.00401329) < 0.001) {
                    hits++;
                    double s8_10 = ss_biquadm(cf, 0.31622777f, 8, 16384);
                    printf("HIT #%d: b0=%.9e a1=%.9f a2=%.9f (sum=%.9e, 4b0/sum=%.6f) | bs4=%.7f bs8=%.7f -7:%.7f -5:%.7f -10_8:%.7f -20:%.7f\n",
                           hits, b0, a1, a2, sum, 4.0*b0/sum, s4_1, s8_1, y7, y5, s8_10, y20);
                }
            }
        }
    }
    printf("Checked %d, hits %d\n", checked, hits);
    return 0;
}
