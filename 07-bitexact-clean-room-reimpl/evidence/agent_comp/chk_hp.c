
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { union { float f; uint32_t u; } v = {x}; return v.u; }
void check_hp_identities(void) {
    double freqs[3] = {200.00006103515625, 1102.7935791015625, 7982.1142578125};
    uint32_t ehp[3] = {0x3f7b4df3, 0x3f6727c9, 0x3eee9a52};
    for (int i = 0; i < 3; i++) {
        double fc = freqs[i];
        double k = tan(M_PI * fc / 48000.0);
        double d = 1.0 + M_SQRT2 * k + k * k;
        float a1 = (float)(2.0 * (k*k - 1.0) / d);
        float a2 = (float)((1.0 - M_SQRT2 * k + k*k) / d);
        float lp = ((1.0f + a2) + a1) * 0.25f;
        /* Candidates for b0_hp purely from (a1, a2, lp): */
        float c1 = 0.5f * (1.0f + a2) - lp;
        float c2 = 0.5f - lp + 0.5f * a2;
        float c3 = (1.0f - a1) * 0.25f + a2 * 0.25f;
        float c4 = (1.0f + a2) * 0.25f - a1 * 0.25f;
        float c5 = 0.25f - 0.25f * a1 + 0.25f * a2;
        float c6 = ((1.0f + a2) * 0.5f) - lp;
        float c7 = (1.0f - (float)(2.0*k/(1.0 + M_SQRT2*k + k*k))) ; /* dummy */
        /* Also check allpass decomposition: LP = 0.5*(1 + AP), HP = 0.5*(1 - AP)? No, AP has b0=a2, b1=a1, b2=1!
           Wait: 0.5*(1 - b0_ap)? No: for 2nd order Butterworth, b0_hp = (1 - a1 + a2)/4.
           Check float32 FMA and non-FMA combinations: */
        float c8 = fmaf(-0.25f, a1, fmaf(0.25f, a2, 0.25f));
        float c9 = 0.5f * (1.0f - (a1 - a2) * 0.5f);
        /* Check double bilinear with float32 k = (float)tan(...)! */
        float kf = (float)k;
        float df = 1.0f + (float)M_SQRT2 * kf + kf * kf;
        float c10 = 1.0f / df;
        float c11 = (1.0f - a1 + a2) / 4.0f;
        /* Check (1 + k)^2 / d? No, hp num is 1/d. What about 1.0 / (float)d vs (1.0f / (1.0f + kf*(sqrt2 + kf))) */
        float c12 = 1.0f / (1.0f + kf * ((float)M_SQRT2 + kf));
        /* Check (1 - b0_lp) ? No. Check double->float a1, a2 via 1 - lp - ... */
        /* Wait: what is (1.0f - 2.0f*lp + a2) * 0.5f? */
        float c13 = (1.0f - 2.0f * lp + a2) * 0.5f;
        printf("f=%8.2f exact=%08x | c1=%08x c2=%08x c3=%08x c4=%08x c5=%08x c8=%08x c9=%08x c10=%08x c12=%08x c13=%08x\n",
               fc, ehp[i], f2u(c1), f2u(c2), f2u(c3), f2u(c4), f2u(c5), f2u(c8), f2u(c9), f2u(c10), f2u(c12), f2u(c13));
    }
}
