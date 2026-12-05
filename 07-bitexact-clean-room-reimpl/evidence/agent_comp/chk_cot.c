
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { union { float f; uint32_t u; } v = {x}; return v.u; }
void check_cot(void) {
    double freqs[3] = {200.00006103515625, 1102.7935791015625, 7982.1142578125};
    uint32_t ea1[3] = {0xbffb42ee, 0xbfe5f26e, 0xbf1f7f6a};
    uint32_t ea2[3] = {0x3f76b1f6, 0x3f50ba49, 0x3e76d4ed};
    uint32_t elp[3] = {0x39306800, 0x3b9aad80, 0x3e1e35d2};
    uint32_t ehp[3] = {0x3f7b4df3, 0x3f6727c9, 0x3eee9a52};
    for (int i = 0; i < 3; i++) {
        double fc = freqs[i];
        /* Test 1: cot in float32 from double tan */
        float c = (float)(1.0 / tan(M_PI * fc / 48000.0));
        float c2 = c * c;
        float d = c2 + (float)M_SQRT2 * c + 1.0f;
        float invd = 1.0f / d;
        float hp1 = c2 * invd;
        float hp2 = c2 / d;
        float a1_1 = 2.0f * (1.0f - c2) * invd;
        float a2_1 = (c2 - (float)M_SQRT2 * c + 1.0f) * invd;
        /* Test 2: float32 cot = 1.0f / tanf(...) */
        float cf = 1.0f / tanf((float)M_PI * (float)fc / 48000.0f);
        float cf2 = cf * cf;
        float df = cf2 + (float)M_SQRT2 * cf + 1.0f;
        float hp3 = cf2 / df;
        float hp4 = cf2 * (1.0f / df);
        /* Test 3: b0_hp = 1.0f - ... via pole radius / state-variable / Linkwitz-Riley */
        /* Wait: what about float32 a0 = 1.0f + alpha, b0_hp = (1 + cos)/2 / a0 with float32 cos/sin? Already tested -> 3f7b4df6 */
        /* Test 4: b0_hp = ((1 - a1) + a2) * 0.25f with float32? Wait: check (float)((1.0 - (double)a1 + (double)a2) * 0.25) */
        double k = tan(M_PI * fc / 48000.0);
        double dd = 1.0 + M_SQRT2*k + k*k;
        float da1 = (float)(2.0*(k*k - 1.0)/dd);
        float da2 = (float)((1.0 - M_SQRT2*k + k*k)/dd);
        /* What if Comp uses Q = 1/sqrt(2) = 0.70710678f, OR a2 = ..., OR b0_hp = (1.0f / (1.0f + k*sqrt2 + k*k)) with FMA? */
        float kf = (float)k;
        float hp5 = 1.0f / fmaf(kf, fmaf(1.0f, kf, (float)M_SQRT2), 1.0f);
        /* What if b0_hp = b0_lp / (k*k) in float32?! */
        float blp = ((1.0f + da2) + da1) * 0.25f;
        float hp6 = blp / (kf * kf);
        printf("f=%8.2f exact_hp=%08x | c2*invd=%08x c2/d=%08x cf2/df=%08x cf2*inv=%08x hp5=%08x blp/k2=%08x\n",
               fc, ehp[i], f2u(hp1), f2u(hp2), f2u(hp3), f2u(hp4), f2u(hp5), f2u(hp6));
        printf("          exact_a1=%08x | a1_1=%08x   exact_a2=%08x | a2_1=%08x\n", ea1[i], f2u(a1_1), ea2[i], f2u(a2_1));
    }
}
