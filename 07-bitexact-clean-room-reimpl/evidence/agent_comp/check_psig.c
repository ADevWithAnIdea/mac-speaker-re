
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void check_P_sig(void) {
    float mk = powf(10.0f, 0.6999993f / 20.0f);
    float in[64 + 512], out[512];
    for (int i = 0; i < 64 + 512; i++) in[i] = mk;
    int Ns[] = {2, 4, 8, 12, 16, 24, 32};
    for (int P = 11; P <= 26; P++) {
        if (P > 15 && P < 23) continue;
        float h[32], hr[32];
        for (int i = 0; i < P; i++) h[i] = (float)sin(M_PI * (double)(i + 1) / (double)(P + 1));
        float sw = 0; vDSP_sve(h, 1, &sw, P); vDSP_vsdiv(h, 1, &sw, h, 1, P);
        for (int i = 0; i < P; i++) hr[P - 1 - i] = h[i];
        printf("P=%2d (IC=1): ", P);
        for (int j = 0; j < 7; j++) {
            vDSP_conv(in, 1, hr, 1, out, 1, Ns[j], P);
            printf("N%d=%x ", Ns[j], f2u(out[0]) & 0xf);
        }
        printf(" | (IC=4): ");
        for (int j = 0; j < 7; j++) {
            vDSP_conv(in, 1, hr, 1, out, 4, Ns[j], P);
            printf("N%d=%x ", Ns[j], f2u(out[0]) & 0xf);
        }
        printf("\n");
    }
}
