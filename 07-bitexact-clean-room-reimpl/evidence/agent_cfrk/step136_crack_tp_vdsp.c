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

    /* Check vDSP_conv for P=12 across bs=1..32! */
    printf("=== 1. vDSP_conv(P=12) pk vs bs ===\n");
    int bss[] = {1,2,3,4,5,6,7,8,12,15,16,32,512};
    for (int bi = 0; bi < 13; bi++) {
        int bs = bss[bi];
        int loc = 205 % bs;
        float pad[512 + 16] = {0}, out[512] = {0};
        for (int m = 0; m < 12; m++) {
            int idx = 11 + loc - m;
            if (idx >= 0) pad[idx] = x37[m];
        }
        /* Wait: if loc < 11, samples came from history -> pad[11 + loc - m] is always >= 0! */
        vDSP_conv(pad, 1, H + 11, -1, out, 1, (vDSP_Length)bs, 12);
        printf("  P=12 bs=%3d(loc=%3d): pk=0x%08x\n", bs, loc, f2u(out[loc]));
    }

    /* Check vDSP_conv for P=16 (4 trailing zeros OR 4 leading zeros) across bs=1..32 and pos=205..220! */
    printf("\n=== 2. vDSP_conv(P=16, 4 trailing zeros) pk vs bs ===\n");
    float H16[16] = {0};
    for (int m = 0; m < 12; m++) H16[m] = H[m];
    for (int bi = 0; bi < 13; bi++) {
        int bs = bss[bi];
        int loc = 205 % bs;
        float pad[512 + 16] = {0}, out[512] = {0};
        for (int m = 0; m < 12; m++) pad[15 + loc - m] = x37[m];
        vDSP_conv(pad, 1, H16 + 15, -1, out, 1, (vDSP_Length)bs, 16);
        printf("  P=16 bs=%3d(loc=%3d): pk=0x%08x\n", bs, loc, f2u(out[loc]));
    }

    /* Check pointer alignment of pad! In stage09_cfrk.c, tp_pad is malloc'd (16-byte aligned).
     * What if pad is shifted by 0, 1, 2, 3 floats?! */
    printf("\n=== 3. vDSP_conv(P=12, N=512) vs pad alignment mod 4 (floats) at pos=205..220 ===\n");
    for (int al = 0; al < 4; al++) {
        printf("  align=%d: ", al);
        for (int d = 0; d < 16; d++) {
            float raw[540] = {0}, out[512] = {0};
            float *pad = raw + al;
            int pos = 205 + d;
            for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
            vDSP_conv(pad, 1, H + 11, -1, out, 1, 512, 12);
            printf("%x", f2u(out[pos]) & 0xf);
        }
        printf("\n");
    }

    /* Check vDSP_conv(P=12, N=512) on DIFFERENT output pointer alignment mod 4! */
    printf("\n=== 4. vDSP_conv(P=12, N=512) vs out alignment mod 4 ===\n");
    for (int al = 0; al < 4; al++) {
        printf("  out_align=%d: ", al);
        for (int d = 0; d < 16; d++) {
            float pad[540] = {0}, raw_out[540] = {0};
            float *out = raw_out + al;
            int pos = 205 + d;
            for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
            vDSP_conv(pad, 1, H + 11, -1, out, 1, 512, 12);
            printf("%x", f2u(out[pos]) & 0xf);
        }
        printf("\n");
    }

    /* Check vDSP_conv(P=12) with 12-tap kernel reversed (correlation) vs H+11,-1 vs vDSP_desamp! */
    printf("\n=== 5. vDSP_desamp(P=12, D=1) vs bs ===\n");
    float Hrev[12];
    for (int m = 0; m < 12; m++) Hrev[m] = H[11 - m];
    for (int bi = 0; bi < 13; bi++) {
        int bs = bss[bi];
        int loc = 205 % bs;
        float pad[512 + 16] = {0}, out[512] = {0};
        for (int m = 0; m < 12; m++) pad[11 + loc - m] = x37[m];
        vDSP_desamp(pad, 1, Hrev, out, (vDSP_Length)bs, 12);
        printf("  desamp bs=%3d(loc=%3d): pk=0x%08x\n", bs, loc, f2u(out[loc]));
    }
    return 0;
}
