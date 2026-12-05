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
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float x4 = buf13[4], x5 = buf13[5], x6 = buf13[6];
    float H12[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    /* Test P = 12..64 and lz = 0..P-12 on 3-tap {4,5,6}, checking if out[205] != out[212]! */
    int found = 0;
    for (int P = 12; P <= 64; P++) {
      for (int lz = 0; lz <= P - 12; lz++) {
        float Hp[64] = {0};
        for (int m = 0; m < 12; m++) Hp[lz + m] = H12[m];
        float p1[600]={0}, p2[600]={0}, o1[512]={0}, o2[512]={0};
        p1[(P-1)+205-(lz+4)] = x4; p1[(P-1)+205-(lz+5)] = x5; p1[(P-1)+205-(lz+6)] = x6;
        p2[(P-1)+212-(lz+4)] = x4; p2[(P-1)+212-(lz+5)] = x5; p2[(P-1)+212-(lz+6)] = x6;
        vDSP_conv(p1, 1, Hp + P - 1, -1, o1, 1, 512, (vDSP_Length)P);
        vDSP_conv(p2, 1, Hp + P - 1, -1, o2, 1, 512, (vDSP_Length)P);
        int d = (int)f2u(o2[212]) - (int)f2u(o1[205]);
        if (d != 0) {
            printf("HIT! P=%2d lz=%2d: o205=%08x o212=%08x diff=%+d\n", P, lz, f2u(o1[205]), f2u(o2[212]), d);
            found++;
        }
      }
    }
    printf("Total hits for 3-tap {4,5,6} across P=12..64: %d\n", found);

    /* ALSO test with 1000 random 3-tap vectors on vDSP_conv(P=12, N=512) to see max |o212 - o205|! */
    int maxd = 0;
    uint32_t rng = 12345;
    for (int t = 0; t < 500; t++) {
        float a[3];
        for (int k = 0; k < 3; k++) { rng = rng * 1664525u + 1013904223u; a[k] = ((float)(rng >> 8) / 8388608.0f) - 1.0f; }
        float p1[560]={0}, p2[560]={0}, o1[512]={0}, o2[512]={0};
        p1[11+205-4]=a[0]; p1[11+205-5]=a[1]; p1[11+205-6]=a[2];
        p2[11+212-4]=a[0]; p2[11+212-5]=a[1]; p2[11+212-6]=a[2];
        vDSP_conv(p1, 1, H12+11, -1, o1, 1, 512, 12);
        vDSP_conv(p2, 1, H12+11, -1, o2, 1, 512, 12);
        int d = abs((int)f2u(o2[212]) - (int)f2u(o1[205]));
        if (d > maxd) maxd = d;
    }
    printf("Max |o212 - o205| on 500 random 3-tap vectors with vDSP_conv(P=12): %d ULPs\n", maxd);
    return 0;
}
