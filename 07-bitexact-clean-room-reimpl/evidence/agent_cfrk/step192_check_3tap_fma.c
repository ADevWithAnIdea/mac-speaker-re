#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    /* 1. Check x37 3-tap m=4,5,6 with ALL possible float32 evaluation orders! */
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float x4 = buf13[4], x5 = buf13[5], x6 = buf13[6];
    float h4 = u2f(0xbde2c4e5u), h5 = u2f(0x3f86b1e8u), h6 = u2f(0x3e18377fu);

    float p4 = x4*h4, p5 = x5*h5, p6 = x6*h6;
    float s1 = (p4 + p5) + p6;
    float s2 = p4 + (p5 + p6);
    float s3 = (p4 + p6) + p5;
    float f1 = fmaf(x6, h6, fmaf(x5, h5, x4*h4));
    float f2 = fmaf(x4, h4, fmaf(x5, h5, x6*h6));
    float f3 = fmaf(x5, h5, fmaf(x4, h4, x6*h6));
    float f4 = fmaf(x5, h5, fmaf(x6, h6, x4*h4));
    double dd = (double)x4*h4 + (double)x5*h5 + (double)x6*h6;
    printf("3-tap x37 (x4=%.6f x5=%.6f x6=%.6f):\n", x4, x5, x6);
    printf("  dd=%.10f (%08x)\n", dd, f2u((float)dd));
    printf("  non-FMA: (4+5)+6=%08x  4+(5+6)=%08x  (4+6)+5=%08x\n", f2u(s1), f2u(s2), f2u(s3));
    printf("  FMA    : 4->5->6=%08x  6->5->4=%08x  6->4->5=%08x  4->6->5=%08x\n", f2u(f1), f2u(f2), f2u(f3), f2u(f4));

    /* Check if vDSP_conv(P=12, F=-1) EVER differs on 3-tap m=4,5,6 across pos=0..31! */
    float H[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    printf("  vDSP_conv(P=12) on 3-tap pos=205..220: ");
    for (int d = 0; d < 16; d++) {
        float pad[560]={0}, out[512]={0};
        pad[11 + 205 + d - 4] = x4; pad[11 + 205 + d - 5] = x5; pad[11 + 205 + d - 6] = x6;
        vDSP_conv(pad, 1, H + 11, -1, out, 1, 512, 12);
        printf("%08x ", f2u(out[205 + d]));
    }
    printf("\n");
    /* Check vDSP_conv with 4x4 kernel? Wait: what about vDSP_f3x3 / vDSP_imgfir / vDSP_fir?
     * Check vDSP_conv with P=12 when x is at indices 0..11 vs 205..216! */
    /* Wait: ALSO check vDSP_conv(pad, 1, H+11, -1, out, 1, 512, 12) when N=512 AND there are OTHER nonzero samples?
     * No! On step138, there were NO other nonzero samples except the probe at 230..250! */
    return 0;
}
