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

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

int main(void) {
    float x[128];
    gen_audio(x, 128, 7777);

    printf("=== 1. Check z1_f at i=13 after n1=13 + SetCoefficientsDouble ===\n");
    {
        double cA[5] = { 1.0009, -1.998, 0.9972, -1.998, 0.9981 };
        double cB[5] = { 0.9876, -1.951, 0.9642, -1.949, 0.9531 };
        float ref[32];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cA, 1, 1);
        const float *p0[1] = {x}; float *o0[1] = {ref};
        vDSP_biquadm(st, p0, 1, o0, 1, 13);
        vDSP_biquadm_SetCoefficientsDouble(st, cB, 0, 0, 1, 1);
        const float *p1[1] = {x + 13}; float *o1[1] = {ref + 13};
        vDSP_biquadm(st, p1, 1, o1, 1, 1);
        vDSP_biquadm_DestroySetup(st);

        float x1 = x[12], x2 = x[11], y1 = ref[12], y2 = ref[11];
        float b0=(float)cB[0], b1=(float)cB[1], b2=(float)cB[2], a1=(float)cB[3], a2=(float)cB[4];
        float z1_f = (float)(cB[1]*(double)x1 + cB[2]*(double)x2 - cB[3]*(double)y1 - cB[4]*(double)y2);
        float z1_g = fmaf(b1, x1, fmaf(-a1, y1, fmaf(-a2, y2, b2 * x2)));
        float z1_h = fmaf(b1, x1, fmaf(-a1, y1, fmaf(b2, x2, -a2 * y2)));
        float z1_i = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b2, x2, b1 * x1)));
        float z1_j = fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2 * y2)));
        float z1_k = (b1 * x1 + b2 * x2) - (a1 * y1 + a2 * y2);
        printf("ref[13] = 0x%08x\n", f2u(ref[13]));
        printf("  fma(b0,x,z1_f) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_f)));
        printf("  fma(b0,x,z1_g) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_g)));
        printf("  fma(b0,x,z1_h) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_h)));
        printf("  fma(b0,x,z1_i) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_i)));
        printf("  fma(b0,x,z1_j) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_j)));
        printf("  fma(b0,x,z1_k) = 0x%08x\n", f2u(fmaf(b0, x[13], z1_k)));
        /* Also check C=2 n1=13 SetCoeff bs2=1! */
        double cA2[10], cB2[10];
        memcpy(cA2, cA, 40); memcpy(cA2+5, cA, 40);
        memcpy(cB2, cB, 40); memcpy(cB2+5, cB, 40);
        float ref2[2][32];
        st = vDSP_biquadm_CreateSetup(cA2, 1, 2);
        const float *p02[2] = {x, x}; float *o02[2] = {ref2[0], ref2[1]};
        vDSP_biquadm(st, p02, 1, o02, 1, 13);
        vDSP_biquadm_SetCoefficientsDouble(st, cB2, 0, 0, 1, 2);
        const float *p12[2] = {x+13, x+13}; float *o12[2] = {ref2[0]+13, ref2[1]+13};
        vDSP_biquadm(st, p12, 1, o12, 1, 1);
        vDSP_biquadm_DestroySetup(st);
        printf("C=2 ref2[13] = 0x%08x (ref2[12]=0x%08x, ref1[12]=0x%08x)\n",
               f2u(ref2[0][13]), f2u(ref2[0][12]), f2u(ref[12]));
    }

    printf("\n=== 2. Inspect SetTargets rule=1 at i=18..31 ===\n");
    {
        double a[10] = { 1.0, 0.2, -0.1, -0.5, 0.25,  1.0, 0.2, -0.1, -0.5, 0.25 };
        double b[10] = { 1.5, -0.3, 0.4, -0.8, 0.5,   1.5, -0.3, 0.4, -0.8, 0.5 };
        float rate = 0.8f, thresh = 0.005f;
        float out[2][32];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(a, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, b, rate, thresh, 0, 0, 1, 2);
        const float *ins[2] = {x, x};
        float *outs[2] = {out[0], out[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 32);
        vDSP_biquadm_DestroySetup(st);

        double cur[5];
        for (int k = 0; k < 5; k++) cur[k] = a[k];
        float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        int conv = 0;
        for (int i = 0; i < 32; i++) {
            double dy = cur[0]*(double)x[i] + cur[1]*(double)x1 + cur[2]*(double)x2 - cur[3]*(double)y1 - cur[4]*(double)y2;
            float y = (float)dy;
            float y_v0 = fmaf((float)b[0], x[i], fmaf(-(float)b[3], y1, fmaf((float)b[1], x1, fmaf(-(float)b[4], y2, (float)b[2]*x2))));
            float y_v1 = fmaf((float)b[0], x[i], fmaf(-(float)b[3], y1, fmaf((float)b[1], x1, fmaf((float)b[2], x2, -(float)b[4]*y2))));
            if (i >= 18) {
                double maxd = 0;
                for (int k = 0; k < 5; k++) if (fabs(b[k] - cur[k]) > maxd) maxd = fabs(b[k] - cur[k]);
                printf("i=%2d conv=%d maxd=%.6g | ref=0x%08x | r1=0x%08x | v0=0x%08x | v1=0x%08x\n",
                       i, conv, maxd, f2u(out[0][i]), f2u(y), f2u(y_v0), f2u(y_v1));
            }
            x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
            if (!conv) {
                int all_done = 1;
                for (int k = 0; k < 5; k++) {
                    double next = cur[k] + (1.0 - (double)rate) * (b[k] - cur[k]);
                    cur[k] = next;
                    if (fabs(b[k] - next) >= (double)thresh) all_done = 0;
                }
                if (all_done) {
                    for (int k = 0; k < 5; k++) cur[k] = b[k];
                    conv = 1;
                }
            }
        }
    }
    return 0;
}
