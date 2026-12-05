#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13];
    fseek(f, 37 * 52, SEEK_SET);
    fread(buf13, 4, 13, f);
    fclose(f);
    float x37[12];
    for (int m = 0; m < 12; m++) x37[m] = buf13[m];

    const float H[12] = {
        -0.008985052f,  0.016120173f, -0.028804940f,  0.051531751f,
        -0.110726977f,  1.052304268f,  0.148649097f, -0.064348511f,
         0.035940055f, -0.021273397f,  0.011891911f,  0.001849819f
    };

    int order[12] = {5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 0, 11};
    float cur[12] = {0};
    printf("Comparing vDSP_conv(P=12) at N=1, 512@205, 512@212 vs dd on x37 tap-by-tap:\n");
    for (int step = 0; step < 12; step++) {
        cur[order[step]] = x37[order[step]];
        double dd = 0;
        for (int m = 0; m < 12; m++) dd += (double)H[m] * (double)cur[m];
        uint32_t udd = f2u((float)dd);

        float pad1[32] = {0}, o1[1];
        for (int m = 0; m < 12; m++) pad1[11 - m] = cur[m];
        vDSP_conv(pad1, 1, H + 11, -1, o1, 1, 1, 12);

        float pad205[523] = {0}, out[512];
        for (int m = 0; m < 12; m++) pad205[11 + 205 - m] = cur[m];
        vDSP_conv(pad205, 1, H + 11, -1, out, 1, 512, 12);
        uint32_t u205 = f2u(out[205]);

        float pad212[523] = {0};
        for (int m = 0; m < 12; m++) pad212[11 + 212 - m] = cur[m];
        vDSP_conv(pad212, 1, H + 11, -1, out, 1, 512, 12);
        uint32_t u212 = f2u(out[212]);

        /* Note: pk higher => out LOWER (sign inverted vs step141!) */
        printf("  +m=%2d(nz=%2d): dd=0x%08x | N1-dd=%+2d  205-dd=%+2d  212-dd=%+2d | 212-205=%+2d\n",
               order[step], step+1, udd,
               (int)f2u(o1[0]) - (int)udd, (int)u205 - (int)udd, (int)u212 - (int)udd,
               (int)u212 - (int)u205);
    }
    return 0;
}
