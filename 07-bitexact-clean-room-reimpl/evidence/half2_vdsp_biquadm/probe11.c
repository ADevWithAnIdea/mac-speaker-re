#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

int main(void) {
    double cA[10] = { 1.0, 0.2, -0.1, -0.5, 0.25,  1.0, 0.2, -0.1, -0.5, 0.25 };
    double cB[10] = { 1.5, -0.3, 0.4, -0.8, 0.5,   1.5, -0.3, 0.4, -0.8, 0.5 };
    float x[32];
    for (int i = 0; i < 32; i++) x[i] = 0.5f * sinf(0.37f * (float)(i + 1));

    /* Test for C=1 and C=2: run 10 samples with cA, call SetCoefficientsDouble(cB), run 10 more samples */
    for (size_t C = 1; C <= 2; C++) {
        float out[2][32];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cA, 1, C);
        const float *i0[2] = {x, x};
        float *o0[2] = {out[0], out[1]};
        vDSP_biquadm(st, i0, 1, o0, 1, 10);
        vDSP_biquadm_SetCoefficientsDouble(st, cB, 0, 0, 1, C);
        const float *i1[2] = {x + 10, x + 10};
        float *o1[2] = {out[0] + 10, out[1] + 10};
        vDSP_biquadm(st, i1, 1, o1, 1, 10);
        vDSP_biquadm_DestroySetup(st);

        /* Compute sample 10 under DF-I state vs TDF-II state */
        float x1 = x[9], x2 = x[8], y1 = out[0][9], y2 = out[0][8];
        float y_df1 = fmaf((float)cB[0], x[10],
                           fmaf(-(float)cB[3], y1,
                                fmaf((float)cB[1], x1,
                                     fmaf(-(float)cB[4], y2, (float)cB[2] * x2))));
        /* TDF-II s1 from cA at step 9 */
        float s2_8 = fmaf(-(float)cA[4], y2, (float)cA[2] * x2);
        float s1_9 = fmaf(-(float)cA[3], y1, fmaf((float)cA[1], x1, s2_8));
        float y_tdf2 = fmaf((float)cB[0], x[10], s1_9);

        printf("C=%zu sample 10 after SetCoefficientsDouble:\n", C);
        printf("  vDSP  = %+.9g (0x%08x)\n", out[0][10], f2u(out[0][10]));
        printf("  DF-I  = %+.9g (0x%08x)\n", y_df1, f2u(y_df1));
        printf("  TDF-II= %+.9g (0x%08x)\n", y_tdf2, f2u(y_tdf2));
    }

    /* Also test SetTargets with DF-I! */
    printf("\n=== Test SetTargets with DF-I (C=1, 2, 4) ===\n");
    {
        float rate = 0.8f, thresh = 0.005f;
        for (size_t C = 1; C <= 2; C++) {
            float out[2][64], out_bs1[2][64];
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cA, 1, C);
            vDSP_biquadm_SetTargetsDouble(st, cB, rate, thresh, 0, 0, 1, C);
            const float *ins[2] = {x, x};
            float *outs[2] = {out[0], out[1]};
            vDSP_biquadm(st, ins, 1, outs, 1, 32);
            vDSP_biquadm_DestroySetup(st);

            st = vDSP_biquadm_CreateSetup(cA, 1, C);
            vDSP_biquadm_SetTargetsDouble(st, cB, rate, thresh, 0, 0, 1, C);
            for (int i = 0; i < 32; i++) {
                const float *pi[2] = {x+i, x+i};
                float *po[2] = {out_bs1[0]+i, out_bs1[1]+i};
                vDSP_biquadm(st, pi, 1, po, 1, 1);
            }
            vDSP_biquadm_DestroySetup(st);

            /* Model DF-I with double coeff update (check s2v=0 vs s2v=1 and thr check) */
            for (int s2v = 0; s2v <= 1; s2v++) {
                double cur[5];
                for (int k = 0; k < 5; k++) cur[k] = cA[k];
                float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
                int d32 = 0, d1 = 0;
                for (int i = 0; i < 32; i++) {
                    float b0=(float)cur[0], b1=(float)cur[1], b2=(float)cur[2], a1=(float)cur[3], a2=(float)cur[4];
                    float tail = s2v ? fmaf(b2, x2, -a2 * y2) : fmaf(-a2, y2, b2 * x2);
                    float y = fmaf(b0, x[i], fmaf(-a1, y1, fmaf(b1, x1, tail)));
                    if (f2u(y) != f2u(out[0][i])) d32++;
                    if (f2u(y) != f2u(out_bs1[0][i])) d1++;
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                    for (int k = 0; k < 5; k++) {
                        double next = cur[k] + (1.0 - (double)rate) * (cB[k] - cur[k]);
                        cur[k] = (fabs(cB[k] - next) < (double)thresh) ? cB[k] : next;
                    }
                }
                printf("  C=%zu DF-I s2v=%d: vs_bs32=%d vs_bs1=%d\n", C, s2v, d32, d1);
            }
        }
    }
    return 0;
}
