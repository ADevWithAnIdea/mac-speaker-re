#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
int main(void) {
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float H[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    float H48[48] = {0}, H48r[48] = {0};
    for (int m = 0; m < 12; m++) { H48[4*m] = H[m]; H48r[4*m] = H[11-m]; }
    for (int fstr = -4; fstr <= 4; fstr += 8) {
        printf("IF=%+d full pos205..220: ", fstr);
        for (int d = 0; d < 16; d++) {
            float pad[560]={0}, out[512]; int pos = 205+d;
            for (int m=0;m<12;m++) pad[11+pos-m] = buf13[m];
            if (fstr == -4) vDSP_conv(pad, 1, H48 + 44, -4, out, 1, 512, 12);
            else vDSP_conv(pad, 1, H48r, +4, out, 1, 512, 12);
            printf("%x", f2u(out[pos]) & 0xf);
        }
        printf(" | 3tap: ");
        for (int d = 0; d < 16; d++) {
            float pad[560]={0}, out[512]; int pos = 205+d;
            for (int m=4;m<=6;m++) pad[11+pos-m] = buf13[m];
            if (fstr == -4) vDSP_conv(pad, 1, H48 + 44, -4, out, 1, 512, 12);
            else vDSP_conv(pad, 1, H48r, +4, out, 1, 512, 12);
            printf("%x", f2u(out[pos]) & 0xf);
        }
        printf("\n");
    }
    return 0;
}
