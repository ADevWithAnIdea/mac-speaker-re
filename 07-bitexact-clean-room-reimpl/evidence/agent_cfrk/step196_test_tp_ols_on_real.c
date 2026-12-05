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
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    float w_hs[24];
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;

    printf("Exact mapping pk -> out[272] around 0x3fb2a437:\n");
    for (int du = -4; du <= 4; du++) {
        float pk = u2f(0x3fb2a437u + (uint32_t)du);
        float gi = T_eff / pk;
        float g_buf[48], g_sm[24];
        for (int i = 0; i < 48; i++) g_buf[i] = gi;
        vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 16, 24);
        float o = 0.5f * g_sm[0];
        printf("  pk=%08x (du=%+d): gi=%08x out=%08x\n", f2u(pk), du, f2u(gi), f2u(o));
    }
    return 0;
}
