
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { union { float f; uint32_t u; } v = {x}; return v.u; }
void check_k2fs(void) {
    double freqs[5] = {100.0, 200.00006103515625, 400.0, 1102.7935791015625, 7982.1142578125};
    uint32_t ehp[5] = {0x3f7da433, 0x3f7b4df3, 0x3f76b1f2, 0x3f6727c9, 0x3eee9a52};
    for (int i = 0; i < 5; i++) {
        double fc = freqs[i];
        float fs = 48000.0f;
        float K = 2.0f * fs;
        float w = K * tanf((float)M_PI * (float)fc / fs);
        float a0 = K*K + (float)M_SQRT2 * w * K + w*w;
        float hp1 = (K*K) / a0;
        /* Also double w -> float32 K*K / a0 */
        double wd = 2.0 * 48000.0 * tan(M_PI * fc / 48000.0);
        float wf = (float)wd;
        float a0b = K*K + (float)M_SQRT2 * wf * K + wf*wf;
        float hp2 = (K*K) / a0b;
        /* Also: 1.0f / (1.0f + sqrt2 * tanf(...) + tanf(...)^2) vs 1.0f / (1.0f + (w/K)*sqrt2 + (w/K)^2) */
        /* Also: State-variable / ZDF: g = tanf(pi*fc/fs); a1_svf = 1/(1 + g*(g + sqrt2)); hp = a1_svf! */
        float g = tanf((float)M_PI * (float)fc / fs);
        float hp3 = 1.0f / (1.0f + g * (g + (float)M_SQRT2));
        float hp4 = 1.0f / (1.0f + g * (float)M_SQRT2 + g * g);
        /* Also: Linkwitz-Riley from cosf(w0), sinf(w0): */
        float w0 = 2.0f * (float)M_PI * (float)fc / fs;
        float c = cosf(w0), s = sinf(w0);
        float alpha = s / (float)M_SQRT2;
        float hp5 = ((1.0f + c) * 0.5f) / (1.0f + alpha);
        /* Also: double w0 with cos/sin -> float32: */
        double w0d = 2.0 * M_PI * fc / 48000.0;
        float cf = (float)cos(w0d), sf = (float)sin(w0d);
        float hp6 = ((1.0f + cf) * 0.5f) / (1.0f + sf * (float)M_SQRT1_2);
        printf("f=%8.2f exact=%08x | K2/a0=%08x K2/a0b=%08x svf1=%08x svf2=%08x rbjf=%08x rbj_df=%08x\n",
               fc, ehp[i], f2u(hp1), f2u(hp2), f2u(hp3), f2u(hp4), f2u(hp5), f2u(hp6));
    }
}
