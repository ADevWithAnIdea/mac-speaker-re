#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
int main(void) {
    float H[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    float pad[560], out[512];
    for (int i = 0; i < 560; i++) pad[i] = 0.75f;
    vDSP_conv(pad, 1, H+11, -1, out, 1, 512, 12);
    printf("vDSP_conv(P=12) on DC=0.75 out[240..255]:\n");
    for (int i = 0; i < 16; i++) printf("  mod16=%2d: %.10f (%08x)\n", i, out[240+i], f2u(out[240+i]));

    /* Also check P=16 l4! */
    float H16[16] = {0};
    for (int m = 0; m < 12; m++) H16[4+m] = H[m];
    vDSP_conv(pad, 1, H16+15, -1, out, 1, 512, 16);
    printf("vDSP_conv(P=16 l4) on DC=0.75 out[240..255]:\n");
    for (int i = 0; i < 16; i++) printf("  mod16=%2d: %.10f (%08x)\n", i, out[240+i], f2u(out[240+i]));
    return 0;
}
