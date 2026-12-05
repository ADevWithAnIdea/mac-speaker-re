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

static double ss_vdsp_nch(const double c[5], float val, int bs, int nch) {
    double cc[20];
    for (int ch = 0; ch < nch; ch++) for (int j = 0; j < 5; j++) cc[ch*5+j] = c[j];
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cc, 1, (vDSP_Length)nch);
    float in[4][16], out[4][16];
    const float *ins[4]; float *outs[4];
    for (int ch = 0; ch < nch; ch++) {
        for (int i = 0; i < bs; i++) in[ch][i] = val;
        ins[ch] = in[ch]; outs[ch] = out[ch];
    }
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[0][i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* 1. Compare vDSP_biquadm 1-ch vs 2-ch vs 4-ch at Q=0.642, 20Hz! */
    double K = tan(M_PI*20.0/48000.0), d = 1 + K/0.642 + K*K;
    double c32[5] = {(float)(K*K/d), (float)(2*K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/0.642+K*K)/d)};
    for (int nch = 1; nch <= 4; nch++) {
        if (nch == 3) continue;
        printf("vDSP_biquadm %d-ch (f32 c): bs1=%.8f bs4=%.8f bs7=%.8f bs8=%.8f\n",
               nch, ss_vdsp_nch(c32, 1.0f, 1, nch), ss_vdsp_nch(c32, 1.0f, 4, nch),
               ss_vdsp_nch(c32, 1.0f, 7, nch), ss_vdsp_nch(c32, 1.0f, 8, nch));
    }

    /* 2. Check our exact bs7 = 1.00371780! Look at Q=0.642 vs oracle bs7! */
    printf("Oracle:                    bs1=1.00000000 bs4=1.00401329 bs7=1.00371780 bs8=1.01366052\n");

    /* 3. For a1=-1.995976448, a2=0.995983243 (our err7=0.0000264 winner!), check what happens
     * when we jitter (a1_d, a2_d) within +-0.5 ULP in double AND test b0_d! */
    printf("\n=== Testing double fractional-ULP jitter around a1=-1.995976448, a2=0.995983243 ===\n");
    float a1f = -1.995976448f, a2f = 0.995983243f, b0f = 1.709985440e-6f;
    double ulp1 = ldexp(1.0, -23), ulp2 = ldexp(1.0, -24);
    double best = 1e9;
    for (int i1 = -4; i1 <= 4; i1++) {
        for (int i2 = -4; i2 <= 4; i2++) {
            double a1d = (double)a1f + i1 * 0.1 * ulp1;
            double a2d = (double)a2f + i2 * 0.1 * ulp2;
            double b0d = 0.25 * (1.0 + a1d + a2d);
            double cd[5] = {b0d, 2*b0d, b0d, a1d, a2d};
            double s4 = ss_vdsp_nch(cd, 1.0f, 4, 1);
            double s8 = ss_vdsp_nch(cd, 1.0f, 8, 1);
            double e = fabs(s4 - 1.00401329) + fabs(s8 - 1.01366052);
            if (e < best) {
                best = e;
                double s7 = ss_vdsp_nch(cd, 1.0f, 7, 1);
                double s8_6 = ss_vdsp_nch(cd, 0.50118723f, 8, 1);
                double s4_6 = ss_vdsp_nch(cd, 0.50118723f, 4, 1);
                double s8_10 = ss_vdsp_nch(cd, 0.31622777f, 8, 1);
                printf("  i1=%+d i2=%+d: e=%.7f | 1:(%.7f,%.7f,%.7f) -6:(%.7f,%.7f) -10_8:%.7f\n",
                       i1, i2, e, s4, s7, s8, s4_6, s8_6, s8_10);
            }
        }
    }

    /* 4. Check ALL 2-ch vDSP_biquadm vs 1-ch! Wait: what about vDSP_biquad (non-m)? */
    {
        double c5[5] = {c32[0], c32[1], c32[2], c32[3], c32[4]};
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(c5, 1);
        for (int bsi = 0; bsi < 4; bsi++) {
            int bs = (bsi==0)?1:(bsi==1)?4:(bsi==2)?7:8;
            float delay[4] = {0,0,0,0}, in[16], out[16];
            for (int i = 0; i < bs; i++) in[i] = 1.0f;
            int nblk = 24576 / bs;
            double acc = 0; int cnt = 0;
            for (int b = 0; b < nblk; b++) {
                vDSP_biquad(st, delay, in, 1, out, 1, (vDSP_Length)bs);
                if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
            }
            printf("vDSP_biquad (non-m) bs=%d: %.8f\n", bs, acc/cnt);
        }
        vDSP_biquad_DestroySetup(st);
    }
    return 0;
}
