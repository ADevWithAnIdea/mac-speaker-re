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

    /* Test 1: vDSP_vsma loop forward (m=0..11) and reverse (m=11..0) on x37 full and 3-tap (m=4,5,6) */
    for (int mode = 0; mode < 4; mode++) {
        printf("=== mode %d (%s) on x37 full ===\n", mode,
               mode==0 ? "vsma m=0..11" : mode==1 ? "vsma m=11..0" : mode==2 ? "vsmul+vadd m=0..11" : "vsmul+vadd m=11..0");
        printf("  pos 205..220 low hex: ");
        for (int d = 0; d < 16; d++) {
            int pos = 205 + d;
            float pad[523] = {0}, out[512] = {0}, tmp[512] = {0};
            for (int m = 0; m < 12; m++) pad[11 + pos - m] = x37[m];
            for (int k = 0; k < 12; k++) {
                int m = (mode == 0 || mode == 2) ? k : (11 - k);
                float hm = H[m];
                if (mode < 2) {
                    vDSP_vsma(pad + (11 - m), 1, &hm, out, 1, out, 1, 512);
                } else {
                    vDSP_vsmul(pad + (11 - m), 1, &hm, tmp, 1, 512);
                    vDSP_vadd(out, 1, tmp, 1, out, 1, 512);
                }
            }
            printf("%x", f2u(out[pos]) & 0xf);
        }
        printf("\n");
    }

    /* Wait: also check 3-tap (m=4,5,6) AND check vDSP_conv with DIFFERENT N (what if Apple uses vDSP_conv in 2-stage 2x->2x?!) */
    /* Wait: check vDSP_conv(pad, 1, H+11, -1, out, 1, N, 12) for 3-tap (m=4,5,6) across ALL d=0..15! */
    printf("\n=== Check 3-tap (m=4,5,6) with vDSP_conv(P=12, N=512) across pos=205..220 ===\n  ");
    for (int d = 0; d < 16; d++) {
        int pos = 205 + d;
        float pad[523] = {0}, out[512] = {0};
        for (int m = 4; m <= 6; m++) pad[11 + pos - m] = x37[m];
        vDSP_conv(pad, 1, H + 11, -1, out, 1, 512, 12);
        printf("%x", f2u(out[pos]) & 0xf);
    }
    printf("\n");

    /* WAIT A SECOND! Test if Apple's 4x TruePeak uses vDSP_fft_zrip (FFT convolution)!
     * No, wait: FFT has period 512, NOT period 16 with {4,5,6,7} mod 16!
     * WHAT IN ACCELERATE HAS EXACT PERIOD 16 WITH {4,5,6,7} mod 16?!
     * Earlier in step136 Section 3, vDSP_conv(P=12, N=512) LITERALLY PRINTED:
     *   6666666555566666  <-- EXACTLY {4,5,6,7} mod 16!!
     * WAIT A SECOND!! CHECK *WHY* vDSP_conv(P=12, N=512) PRINTED 6666666555566666!
     * Check vDSP_conv(P=12, N=512) with 3-tap (m=4,5,6) at pos=205..220 AND check `g_sm` (w_hs)!
     */
    printf("\n=== WAIT A SECOND! Check w_hs vDSP_conv(N=512, P=24) at pos=205..220! ===\n");
    float w_hs[24];
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);

    /* Check w_hs output at 272 when g_hold starts at 205+d (d=0..15) for CONSTANT gi! */
    float gi = T_eff / 1.4509455f;
    printf("  gi=0x%08x, g_sm[272] as start=205+d (d=0..15): ", f2u(gi));
    for (int d = 0; d < 16; d++) {
        float gb[512 + 23];
        for (int i = 0; i < 535; i++) gb[i] = 1.0f;
        for (int i = 205 + d; i < 205 + d + 74; i++) gb[23 + i] = gi;
        float gsm[512];
        vDSP_conv(gb, 1, w_hs + 23, -1, gsm, 1, 512, 24);
        printf("%x", f2u(0.5f * gsm[272]) & 0xf);
    }
    printf("\n");
    return 0;
}
