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

    printf("=== 1. Inspect n1=13, bs2=1 at i=13 (after SetCoefficientsDouble) ===\n");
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
        float v_s2v1 = fmaf(b0, x[13], fmaf(-a1, y1, fmaf(b1, x1, fmaf(b2, x2, -a2 * y2))));
        float v_s2v0 = fmaf(b0, x[13], fmaf(-a1, y1, fmaf(b1, x1, fmaf(-a2, y2, b2 * x2))));
        float v_z1m0 = fmaf(b0, x[13], fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b1, x1, b2 * x2))));
        float v_dbl  = (float)(cB[0]*(double)x[13] + cB[1]*(double)x1 + cB[2]*(double)x2 - cB[3]*(double)y1 - cB[4]*(double)y2);
        printf("ref[13] = 0x%08x\n", f2u(ref[13]));
        printf("v_s2v1  = 0x%08x\n", f2u(v_s2v1));
        printf("v_s2v0  = 0x%08x\n", f2u(v_s2v0));
        printf("v_z1m0  = 0x%08x\n", f2u(v_z1m0));
        printf("v_dbl   = 0x%08x\n", f2u(v_dbl));

        /* Also test WITHOUT SetCoefficientsDouble, just 13 + 1! */
        float ref_no[32];
        st = vDSP_biquadm_CreateSetup(cA, 1, 1);
        o0[0] = ref_no;
        vDSP_biquadm(st, p0, 1, o0, 1, 13);
        o1[0] = ref_no + 13;
        vDSP_biquadm(st, p1, 1, o1, 1, 1);
        vDSP_biquadm_DestroySetup(st);
        float a_b0=(float)cA[0], a_b1=(float)cA[1], a_b2=(float)cA[2], a_a1=(float)cA[3], a_a2=(float)cA[4];
        float no_s2v1 = fmaf(a_b0, x[13], fmaf(-a_a1, ref_no[12], fmaf(a_b1, x[12], fmaf(a_b2, x[11], -a_a2 * ref_no[11]))));
        float no_s2v0 = fmaf(a_b0, x[13], fmaf(-a_a1, ref_no[12], fmaf(a_b1, x[12], fmaf(-a_a2, ref_no[11], a_b2 * x[11]))));
        printf("NO SetCoeff: ref[13]=0x%08x no_s2v1=0x%08x no_s2v0=0x%08x\n",
               f2u(ref_no[13]), f2u(no_s2v1), f2u(no_s2v0));

        /* Now test n1=8, SetCoefficientsDouble(cB), then bs2=4 at i=8! */
        float ref8[32];
        st = vDSP_biquadm_CreateSetup(cA, 1, 1);
        o0[0] = ref8;
        vDSP_biquadm(st, p0, 1, o0, 1, 8);
        vDSP_biquadm_SetCoefficientsDouble(st, cB, 0, 0, 1, 1);
        const float *p8[1] = {x + 8}; float *o8[1] = {ref8 + 8};
        vDSP_biquadm(st, p8, 1, o8, 1, 4);
        vDSP_biquadm_DestroySetup(st);

        float x1_8 = x[7], x2_8 = x[6], y1_8 = ref8[7], y2_8 = ref8[6];
        float z1_a = fmaf(-a1, y1_8, fmaf(-a2, y2_8, fmaf(b1, x1_8, b2 * x2_8)));
        float z1_b = fmaf(-a1, y1_8, fmaf(b1, x1_8, fmaf(-a2, y2_8, b2 * x2_8)));
        float z1_c = fmaf(-a1, y1_8, fmaf(b1, x1_8, fmaf(b2, x2_8, -a2 * y2_8)));
        float z1_d = fmaf(b1, x1_8, fmaf(-a1, y1_8, fmaf(-a2, y2_8, b2 * x2_8)));
        float z1_e = fmaf(b1, x1_8, fmaf(-a1, y1_8, fmaf(b2, x2_8, -a2 * y2_8)));
        float z1_f = (float)(cB[1]*(double)x1_8 + cB[2]*(double)x2_8 - cB[3]*(double)y1_8 - cB[4]*(double)y2_8);
        /* Remember Tier3 k=0 is: acc = fmaf(C2[0]=0, z2, fmaf(C1[0]=1, z1, H[0]*x[8])) = fmaf(1, z1, b0*x[8]) = b0*x[8] + z1! */
        printf("\nn1=8 SetCoeff bs2=4: ref[8]=0x%08x\n", f2u(ref8[8]));
        printf("  b0*x+z1_a = 0x%08x  fma(b0,x,z1_a)=0x%08x\n", f2u(b0*x[8]+z1_a), f2u(fmaf(b0,x[8],z1_a)));
        printf("  b0*x+z1_b = 0x%08x  fma(b0,x,z1_b)=0x%08x\n", f2u(b0*x[8]+z1_b), f2u(fmaf(b0,x[8],z1_b)));
        printf("  b0*x+z1_c = 0x%08x  fma(b0,x,z1_c)=0x%08x\n", f2u(b0*x[8]+z1_c), f2u(fmaf(b0,x[8],z1_c)));
        printf("  b0*x+z1_d = 0x%08x  fma(b0,x,z1_d)=0x%08x\n", f2u(b0*x[8]+z1_d), f2u(fmaf(b0,x[8],z1_d)));
        printf("  b0*x+z1_e = 0x%08x  fma(b0,x,z1_e)=0x%08x\n", f2u(b0*x[8]+z1_e), f2u(fmaf(b0,x[8],z1_e)));
        printf("  b0*x+z1_f = 0x%08x  fma(b0,x,z1_f)=0x%08x\n", f2u(b0*x[8]+z1_f), f2u(fmaf(b0,x[8],z1_f)));
    }

    printf("\n=== 2. Inspect SetTargets around i=16..31 ===\n");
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

        /* Test 3 snap rules:
         * R0: snap each coeff independently when |b[k]-next| < thresh
         * R1: snap ALL 5 coeffs together ONLY when ALL 5 have |b[k]-next| < thresh
         * R2: once ALL 5 converged, switch to float32 v0 for remaining samples in the block!
         */
        for (int rule = 0; rule < 4; rule++) {
            double cur[5];
            for (int k = 0; k < 5; k++) cur[k] = a[k];
            float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            int converged = 0;
            int diffs = 0, first = -1;
            for (int i = 0; i < 32; i++) {
                float y;
                if (converged && (rule == 2 || rule == 3)) {
                    float b0=(float)cur[0], b1=(float)cur[1], b2=(float)cur[2], a1=(float)cur[3], a2=(float)cur[4];
                    y = fmaf(b0, x[i], fmaf(-a1, y1, fmaf(b1, x1, fmaf(-a2, y2, b2 * x2))));
                } else {
                    double dy = cur[0]*(double)x[i] + cur[1]*(double)x1 + cur[2]*(double)x2 - cur[3]*(double)y1 - cur[4]*(double)y2;
                    y = (float)dy;
                }
                if (f2u(y) != f2u(out[0][i])) { diffs++; if (first < 0) first = i; }
                x2 = x1; x1 = x[i]; y2 = y1; y1 = y;

                if (!converged) {
                    int all_done = 1;
                    for (int k = 0; k < 5; k++) {
                        double next = cur[k] + (1.0 - (double)rate) * (b[k] - cur[k]);
                        if (rule == 0 || rule == 2) {
                            if (fabs(b[k] - next) < (double)thresh) cur[k] = b[k];
                            else { cur[k] = next; all_done = 0; }
                        } else {
                            cur[k] = next;
                            if (fabs(b[k] - next) >= (double)thresh) all_done = 0;
                        }
                    }
                    if (all_done) {
                        for (int k = 0; k < 5; k++) cur[k] = b[k];
                        converged = 1;
                    }
                }
            }
            printf("  rule=%d: diffs=%d first=%d\n", rule, diffs, first);
        }
    }
    return 0;
}
