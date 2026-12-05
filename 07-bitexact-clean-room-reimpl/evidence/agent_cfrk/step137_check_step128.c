#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct { float x[12]; float out_ref; } Sample;

static float w_hs[24], T_eff;

static float eval_out_exact512(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[512 + 23];
    for (int i = 0; i < 512 + 23; i++) g_buf[i] = 1.0f;
    for (int i = 205; i < 205 + 74; i++) g_buf[23 + i] = gi;
    float g_sm[512];
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 512, 24);
    return 0.5f * g_sm[256];
}

/* Invert exact float32 pk interval for out_ref */
static void inv_pk(float out_ref, uint32_t *u_lo, uint32_t *u_hi) {
    float pk_est = T_eff / (out_ref / 0.5f);
    uint32_t uc = f2u(pk_est);
    *u_lo = 0; *u_hi = 0;
    for (int du = -20; du <= 20; du++) {
        uint32_t u = uc + (uint32_t)du;
        if (f2u(eval_out_exact512(u2f(u))) == f2u(out_ref)) {
            if (*u_lo == 0) *u_lo = u;
            *u_hi = u;
        }
    }
}

int main(void) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;

    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    Sample s[150];
    fread(s, sizeof(Sample), 150, f);
    fclose(f);

    /* First check exact pk intervals vs double dot product for all 150! */
    const double H[12] = {
        -0.008985052,  0.016120173, -0.028804940,  0.051531751,
        -0.110726977,  1.052304268,  0.148649097, -0.064348511,
         0.035940055, -0.021273397,  0.011891911,  0.001849819
    };
    float Hf[12];
    for (int m = 0; m < 12; m++) Hf[m] = (float)H[m];

    /* Check eval_out_exact512 vs vDSP_conv(N=16) */
    int diff_ev = 0;
    int max_pk_ulp = 0;
    int n_out_of_range = 0;
    double sum_err = 0.0;
    for (int i = 0; i < 150; i++) {
        uint32_t lo, hi;
        inv_pk(s[i].out_ref, &lo, &hi);
        /* Compute vDSP_conv(N=512, P=12) at pos=205 */
        float pad[512 + 11] = {0}, out[512];
        for (int m = 0; m < 12; m++) pad[11 + 205 - m] = s[i].x[m];
        vDSP_conv(pad, 1, Hf + 11, -1, out, 1, 512, 12);
        uint32_t up = f2u(fabsf(out[205]));
        int du = 0;
        if (up < lo) du = (int)up - (int)lo;
        else if (up > hi) du = (int)up - (int)hi;
        if (du != 0) {
            n_out_of_range++;
            if (abs(du) > max_pk_ulp) max_pk_ulp = abs(du);
        }
        /* Compare against double dot */
        double dd = 0;
        for (int m = 0; m < 12; m++) dd += H[m] * (double)s[i].x[m];
        double pk_mid = 0.5 * ((double)u2f(lo) + (double)u2f(hi));
        sum_err += (fabs(dd) - pk_mid);
        if (i < 12 || abs(du) >= 2) {
            printf("  t=%3d: lo=0x%08x hi=0x%08x | vdsp512=0x%08x (du=%+d) | dd-mid=%+.3e\n",
                   i, lo, hi, up, du, fabs(dd) - pk_mid);
        }
    }
    printf("Summary (P18_old, vDSP_conv N=512 P=12): out_of_range=%d/150 max_pk_ulp=%d mean(dd-mid)=%+.3e\n",
           n_out_of_range, max_pk_ulp, sum_err / 150.0);

    /* Wait: check what happens if we test P18 with N=512, P=16 (4 leading or 4 trailing zeros), and 48-tap! */
    for (int lead = 0; lead <= 4; lead++) {
        float H16[16] = {0};
        for (int m = 0; m < 12; m++) H16[lead + m] = Hf[m];
        int nr = 0, mu = 0;
        for (int i = 0; i < 150; i++) {
            uint32_t lo, hi;
            inv_pk(s[i].out_ref, &lo, &hi);
            float pad[512 + 15] = {0}, out[512];
            for (int m = 0; m < 12; m++) pad[15 + 205 - (lead + m)] = s[i].x[m];
            vDSP_conv(pad, 1, H16 + 15, -1, out, 1, 512, 16);
            uint32_t up = f2u(fabsf(out[205]));
            int du = (up < lo) ? ((int)up - (int)lo) : ((up > hi) ? ((int)up - (int)hi) : 0);
            if (du != 0) { nr++; if (abs(du) > mu) mu = abs(du); }
        }
        printf("  P=16 lead=%d: out_of_range=%d/150 max_pk_ulp=%d\n", lead, nr, mu);
    }
    return 0;
}
