#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
int main(void) {
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float x4 = buf13[4], x5 = buf13[5], x6 = buf13[6];
    float H[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    uint32_t u4_0 = f2u(H[4]), u6_0 = f2u(H[6]);
    for (int d4 = -10; d4 <= 10; d4++) {
      for (int d6 = -10; d6 <= 10; d6++) {
        H[4] = u2f(u4_0 + (uint32_t)d4);
        H[6] = u2f(u6_0 + (uint32_t)d6);
        float p1[560]={0}, p2[560]={0}, o1[512], o2[512];
        p1[11+205-4]=x4; p1[11+205-5]=x5; p1[11+205-6]=x6;
        p2[11+212-4]=x4; p2[11+212-5]=x5; p2[11+212-6]=x6;
        vDSP_conv(p1, 1, H+11, -1, o1, 1, 512, 12);
        vDSP_conv(p2, 1, H+11, -1, o2, 1, 512, 12);
        if (f2u(o1[205]) == 0x3fb2a437u && f2u(o2[212]) == 0x3fb2a436u) {
            printf("EXACT HIT (P=12): d4=%+d (%08x) d6=%+d (%08x)\n", d4, f2u(H[4]), d6, f2u(H[6]));
        }
      }
    }
    return 0;
}
