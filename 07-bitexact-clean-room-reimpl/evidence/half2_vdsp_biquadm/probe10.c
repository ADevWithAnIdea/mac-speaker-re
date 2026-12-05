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
    /* Probe each coeff individually by choosing x and initial/target coeffs */
    double c_init[10] = { 1.0, 0.2, -0.1, -0.5, 0.25,   1.0, 0.2, -0.1, -0.5, 0.25 };
    double c_targ[10] = { 1.5, -0.3, 0.4, -0.8, 0.5,    1.5, -0.3, 0.4, -0.8, 0.5 };
    float x[32];
    for (int i = 0; i < 32; i++) x[i] = 0.5f * sinf(0.37f * (float)(i + 1));

    float out32[2][32], out1[2][32];
    float rate = 0.5f, thresh = 0.01f;

    vDSP_biquadm_Setup s1 = vDSP_biquadm_CreateSetup(c_init, 1, 2);
    vDSP_biquadm_SetTargetsDouble(s1, c_targ, rate, thresh, 0, 0, 1, 2);
    const float *ins[2] = {x, x};
    float *o32[2] = {out32[0], out32[1]};
    vDSP_biquadm(s1, ins, 1, o32, 1, 32);
    vDSP_biquadm_DestroySetup(s1);

    vDSP_biquadm_Setup s2 = vDSP_biquadm_CreateSetup(c_init, 1, 2);
    vDSP_biquadm_SetTargetsDouble(s2, c_targ, rate, thresh, 0, 0, 1, 2);
    for (int i = 0; i < 32; i++) {
        const float *pi[2] = {x + i, x + i};
        float *po[2] = {out1[0] + i, out1[1] + i};
        vDSP_biquadm(s2, pi, 1, po, 1, 1);
    }
    vDSP_biquadm_DestroySetup(s2);

    /* Compare against float32 TDF2 with cur updated BEFORE or AFTER each sample (double update) */
    double cur[5];
    for (int k = 0; k < 5; k++) cur[k] = c_init[k];
    float z1 = 0, z2 = 0;
    printf(" i |    bs=32     |     bs=1     |  model_v0    |  model_v1\n");
    double cur_v1[5];
    for (int k = 0; k < 5; k++) cur_v1[k] = c_init[k];
    float z1_1 = 0, z2_1 = 0;
    for (int i = 0; i < 16; i++) {
        float b0=(float)cur[0], b1=(float)cur[1], b2=(float)cur[2], a1=(float)cur[3], a2=(float)cur[4];
        float y0 = fmaf(b0, x[i], z1);
        z1 = fmaf(-a1, y0, fmaf(b1, x[i], z2));
        z2 = fmaf(-a2, y0, b2 * x[i]);

        float y1 = fmaf(b0, x[i], z1_1);
        z1_1 = fmaf(-a1, y1, fmaf(b1, x[i], z2_1));
        z2_1 = fmaf(b2, x[i], -a2 * y1);

        printf("%2d | %+.9g (0x%08x) | %+.9g (0x%08x) | %+.9g (0x%08x) | %+.9g (0x%08x)\n",
               i, out32[0][i], f2u(out32[0][i]),
               out1[0][i], f2u(out1[0][i]),
               y0, f2u(y0), y1, f2u(y1));
        for (int k = 0; k < 5; k++) {
            double next = cur[k] + (1.0 - (double)rate) * (c_targ[k] - cur[k]);
            cur[k] = (fabs(c_targ[k] - next) < (double)thresh) ? c_targ[k] : next;
        }
    }
    return 0;
}
