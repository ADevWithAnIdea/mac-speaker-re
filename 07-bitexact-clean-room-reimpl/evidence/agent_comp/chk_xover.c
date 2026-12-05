
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { union { float f; uint32_t u; } v = {x}; return v.u; }
void check_xover_coefs(void) {
    double freqs[3] = {200.00006103515625, 1102.7935791015625, 7982.1142578125};
    uint32_t ea1[3] = {0xbffb42ee, 0xbfe5f26e, 0xbf1f7f6a};
    uint32_t ea2[3] = {0x3f76b1f6, 0x3f50ba49, 0x3e76d4ed};
    uint32_t elp[3] = {0x39306800, 0x3b9aad80, 0x3e1e35d2};
    uint32_t ehp[3] = {0x3f7b4df3, 0x3f6727c9, 0x3eee9a52};
    for (int i = 0; i < 3; i++) {
        double fc = freqs[i];
        double k = tan(M_PI * fc / 48000.0);
        double d = 1.0 + M_SQRT2 * k + k * k;
        float a1 = (float)(2.0 * (k*k - 1.0) / d);
        float a2 = (float)((1.0 - M_SQRT2 * k + k*k) / d);
        float lp1 = ((1.0f + a2) + a1) * 0.25f;
        float hp1 = (float)(1.0 / d);
        float hp2 = (1.0f - a1 + a2) * 0.25f;
        /* Check float32 k: */
        float kf = tanf((float)M_PI * (float)fc / 48000.0f);
        float df = 1.0f + (float)M_SQRT2 * kf + kf * kf;
        float hpf = 1.0f / df;
        /* Check (1 + k)^2 / ... or (1 - b0_lp*...)? Wait: check 1.0f / (1 + sqrt2*k + k^2) with FMA! */
        double w = 2.0 * M_PI * fc / 48000.0;
        double cw = cos(w), sw = sin(w), al = sw * M_SQRT1_2;
        double r_a0 = 1.0 + al;
        float r_a1 = (float)(-2.0 * cw / r_a0);
        float r_a2 = (float)((1.0 - al) / r_a0);
        float r_lp = (float)(((1.0 - cw) * 0.5) / r_a0);
        float r_hp = (float)(((1.0 + cw) * 0.5) / r_a0);
        /* Also float32 RBJ! */
        float wf = 2.0f * (float)M_PI * (float)fc / 48000.0f;
        float cwf = cosf(wf), swf = sinf(wf), alf = swf * (float)M_SQRT1_2;
        float ra0f = 1.0f + alf;
        float rhpf = ((1.0f + cwf) * 0.5f) / ra0f;
        printf("f=%.3f:\n", fc);
        printf("  a1: exact=%08x  bl=%08x  rbj=%08x\n", ea1[i], f2u(a1), f2u(r_a1));
        printf("  a2: exact=%08x  bl=%08x  rbj=%08x\n", ea2[i], f2u(a2), f2u(r_a2));
        printf("  lp: exact=%08x  f32=%08x rbj=%08x\n", elp[i], f2u(lp1), f2u(r_lp));
        printf("  hp: exact=%08x  1/d=%08x f32=%08x kf=%08x rbj=%08x rbjf=%08x\n", ehp[i], f2u(hp1), f2u(hp2), f2u(hpf), f2u(r_hp), f2u(rhpf));
    }
}
