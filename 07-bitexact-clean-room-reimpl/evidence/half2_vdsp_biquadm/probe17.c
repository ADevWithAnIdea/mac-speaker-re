#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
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
    float x[4][128];
    for (int c = 0; c < 4; c++) gen_audio(x[c], 128, 1000 + c * 77);

    printf("=== 1. Partial SetTargets: C=2, S=2, only ch=0 sec=0 ramps ===\n");
    {
        double init[2 * 2 * 5] = {
            /* s0 c0 */ 1.0, 0.2, -0.1, -0.5, 0.25,
            /* s0 c1 */ 0.9, -0.4, 0.2, -0.7, 0.3,
            /* s1 c0 */ 1.1, -0.3, 0.15, -0.6, 0.2,
            /* s1 c1 */ 0.95, 0.1, -0.05, -0.4, 0.15
        };
        double targ_one[5] = { 1.5, -0.3, 0.4, -0.8, 0.5 };
        float out[2][128], out_c1_static[2][128];

        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(init, 2, 2);
        vDSP_biquadm_SetTargetsDouble(st, targ_one, 0.8f, 0.005f, 0, 0, 1, 1);
        const float *ins[2] = {x[0], x[1]};
        float *outs[2] = {out[0], out[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 128);
        vDSP_biquadm_DestroySetup(st);

        /* Compare ch1 (which is NOT ramping) against normal C=2 bs=128 vs bs=1! */
        vDSP_biquadm_Setup st2 = vDSP_biquadm_CreateSetup(init, 2, 2);
        float *o2[2] = {out_c1_static[0], out_c1_static[1]};
        vDSP_biquadm(st2, ins, 1, o2, 1, 128);
        vDSP_biquadm_DestroySetup(st2);

        int d_ch1_fast = 0;
        for (int i = 0; i < 128; i++)
            if (f2u(out[1][i]) != f2u(out_c1_static[1][i])) d_ch1_fast++;
        printf("ch1 (non-ramping) vs static C=2 bs=128: %d diffs\n", d_ch1_fast);

        /* Also compare ch1 against double DF-I for i=0..20 then fast v0 for i=21..127! */
        double s_x1[2]={0}, s_x2[2]={0}, s_y1[2]={0}, s_y2[2]={0};
        int d_ch1_dbl = 0;
        for (int i = 0; i < 21; i++) {
            float xi = x[1][i];
            for (int s = 0; s < 2; s++) {
                const double *p = init + (s * 2 + 1) * 5;
                double dy = p[0]*(double)xi + p[1]*s_x1[s] + p[2]*s_x2[s] - p[3]*s_y1[s] - p[4]*s_y2[s];
                float y = (float)dy;
                s_x2[s] = s_x1[s]; s_x1[s] = xi; s_y2[s] = s_y1[s]; s_y1[s] = y;
                xi = y;
            }
            if (f2u(xi) != f2u(out[1][i])) d_ch1_dbl++;
        }
        printf("ch1 (i=0..20 while ch0 ramps) vs double DF-I: %d diffs\n", d_ch1_dbl);
    }

    printf("\n=== 2. C=1 SetTargets -> convergence mid-block -> Tier3 or scalar? ===\n");
    {
        double a[5] = { 1.0, 0.2, -0.1, -0.5, 0.25 };
        double b[5] = { 1.5, -0.3, 0.4, -0.8, 0.5 };
        float out[128], out_split[128];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(a, 1, 1);
        vDSP_biquadm_SetTargetsDouble(st, b, 0.8f, 0.005f, 0, 0, 1, 1);
        const float *ins[1] = {x[0]}; float *outs[1] = {out};
        vDSP_biquadm(st, ins, 1, outs, 1, 128);
        vDSP_biquadm_DestroySetup(st);

        /* Compare splitting right at convergence i=21: 21 samples + 107 samples! */
        st = vDSP_biquadm_CreateSetup(a, 1, 1);
        vDSP_biquadm_SetTargetsDouble(st, b, 0.8f, 0.005f, 0, 0, 1, 1);
        float *o0[1] = {out_split};
        vDSP_biquadm(st, ins, 1, o0, 1, 21);
        const float *i1[1] = {x[0]+21}; float *o1[1] = {out_split+21};
        vDSP_biquadm(st, i1, 1, o1, 1, 107);
        vDSP_biquadm_DestroySetup(st);

        int d = 0;
        for (int i = 0; i < 128; i++) if (f2u(out[i]) != f2u(out_split[i])) d++;
        printf("C=1 SetTargets 128 vs split(21, 107): %d diffs\n", d);
    }

    printf("\n=== 3. SetActiveFilters all-false with stride IX=2, IY=3 ===\n");
    {
        double init[2 * 2 * 5] = { 1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0 };
        bool off[2] = {false, false};
        float in_s[2][256], out_s[2][384];
        memset(out_s, 0x55, sizeof(out_s));
        for (int c = 0; c < 2; c++)
            for (int i = 0; i < 64; i++)
                in_s[c][i * 2] = x[c][i];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(init, 2, 2);
        vDSP_biquadm_SetActiveFilters(st, off);
        const float *ins[2] = {in_s[0], in_s[1]};
        float *outs[2] = {out_s[0], out_s[1]};
        vDSP_biquadm(st, ins, 2, outs, 3, 64);
        vDSP_biquadm_DestroySetup(st);
        int d = 0;
        for (int c = 0; c < 2; c++)
            for (int i = 0; i < 64; i++)
                if (f2u(out_s[c][i * 3]) != f2u(x[c][i])) d++;
        printf("All-inactive copy IX=2 IY=3: %d diffs\n", d);
    }

    return 0;
}
