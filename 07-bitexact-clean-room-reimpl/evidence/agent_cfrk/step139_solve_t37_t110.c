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

int main(void) {
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    Sample s[150];
    fread(s, sizeof(Sample), 150, f);
    fclose(f);

    const float H[12] = {
        -0.008985052f,  0.016120173f, -0.028804940f,  0.051531751f,
        -0.110726977f,  1.052304268f,  0.148649097f, -0.064348511f,
         0.035940055f, -0.021273397f,  0.011891911f,  0.001849819f
    };

    /* Check t=37 and t=110 with different dot product methods AND different vDSP_conv P lengths! */
    int ts[] = {37, 110, 73, 103};
    for (int ti = 0; ti < 4; ti++) {
        int t = ts[ti];
        const float *x = s[t].x;
        double dd = 0;
        for (int m = 0; m < 12; m++) dd += (double)H[m] * (double)x[m];
        float sf_fwd = 0, sf_rev = 0, fma_fwd = 0, fma_rev = 0;
        for (int m = 0; m < 12; m++) sf_fwd += x[m] * H[m];
        for (int m = 11; m >= 0; m--) sf_rev += x[m] * H[m];
        for (int m = 0; m < 12; m++) fma_fwd = fmaf(x[m], H[m], fma_fwd);
        for (int m = 11; m >= 0; m--) fma_rev = fmaf(x[m], H[m], fma_rev);
        float dp = 0;
        vDSP_dotpr(x, 1, H, 1, &dp, 12);

        printf("=== t=%d (dd=%.9f 0x%08x) ===\n", t, dd, f2u((float)dd));
        printf("  sf_fwd =0x%08x  sf_rev =0x%08x  fma_fwd=0x%08x  fma_rev=0x%08x  dotpr=0x%08x\n",
               f2u(sf_fwd), f2u(sf_rev), f2u(fma_fwd), f2u(fma_rev), f2u(dp));

        /* Test vDSP_conv for P = 12..24 (zero-padded) at N=1, N=15, N=16, N=512 (pos=205 and pos=212) */
        for (int P = 12; P <= 20; P++) {
            float Hp[32] = {0};
            for (int m = 0; m < 12; m++) Hp[m] = H[m];
            float pad[544] = {0}, out[512];
            for (int m = 0; m < 12; m++) pad[(P - 1) + 205 - m] = x[m];
            vDSP_conv(pad, 1, Hp + P - 1, -1, out, 1, 512, (vDSP_Length)P);
            uint32_t u205 = f2u(out[205]);
            float pad2[544] = {0};
            for (int m = 0; m < 12; m++) pad2[(P - 1) + 212 - m] = x[m];
            vDSP_conv(pad2, 1, Hp + P - 1, -1, out, 1, 512, (vDSP_Length)P);
            uint32_t u212 = f2u(out[212]);
            /* N=1 */
            float pad1[32] = {0}, o1[1];
            for (int m = 0; m < 12; m++) pad1[(P - 1) - m] = x[m];
            vDSP_conv(pad1, 1, Hp + P - 1, -1, o1, 1, 1, (vDSP_Length)P);
            uint32_t u1 = f2u(o1[0]);
            if (u205 != u1 || u205 != u212 || P == 12 || P == 16) {
                printf("  vDSP_conv P=%2d: N=1:0x%08x  N=512@205:0x%08x  N=512@212:0x%08x\n", P, u1, u205, u212);
            }
        }
    }
    return 0;
}
