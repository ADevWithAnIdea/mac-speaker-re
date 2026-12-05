#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    // Test vDSP_biquadm (2 channels) on const 1.0 and 0.1734115183 with 1-pole r=exp(-1/80)
    double r = exp(-1.0 / 80.0);
    double coeffs[10] = { 1.0 - r, 0, 0, -r, 0,  1.0 - r, 0, 0, -r, 0 };
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 1, 2);

    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    for (int gi = 0; gi < 4; gi++) {
        float g = gs[gi];
        float x0[512], x1[512], y0[512], y1[512];
        for (int i = 0; i < 512; i++) x0[i] = x1[i] = g;
        // warmup with 2048 samples of g? Or set state via ResetState + warmup!
        vDSP_biquadm_ResetState(s);
        const float *ins[2] = {x0, x1};
        float *outs[2] = {y0, y1};
        for (int w = 0; w < 8; w++) vDSP_biquadm(s, ins, 1, outs, 1, 512);
        uint32_t ug = bits(g);
        printf("vDSP_biquadm g=%.9g: [0..15]=", g);
        for (int i = 0; i < 16; i++) printf("%d ", (int)bits(y0[i]) - (int)ug);
        printf("\n");
    }
    vDSP_biquadm_DestroySetup(s);

    // Also test vDSP_deq22 on const g!
    for (int gi = 0; gi < 4; gi++) {
        float g = gs[gi];
        float x[514], y[514];
        for (int i = 0; i < 514; i++) { x[i] = g; y[i] = g; }
        float f[5] = { (float)(1.0 - r), 0.0f, 0.0f, (float)(-r), 0.0f };
        vDSP_deq22(x, 1, f, y, 1, 512);
        uint32_t ug = bits(g);
        printf("vDSP_deq22   g=%.9g: [0..15]=", g);
        for (int i = 0; i < 16; i++) printf("%d ", (int)bits(y[i+2]) - (int)ug);
        printf("\n");
    }

    // Also test FMA Hillis-Steele 8-wide & 4-wide & scalar FMA!
    {
        float rf = (float)r, bf = 1.0f - rf;
        float r2 = rf * rf, r4 = r2 * r2;
        float rp[8]; rp[0] = rf; for (int k = 1; k < 8; k++) rp[k] = rp[k-1] * rf;
        for (int gi = 0; gi < 4; gi++) {
            float g = gs[gi], yp = g;
            float y[512];
            for (int blk = 0; blk < 512; blk += 8) {
                float s0[8];
                for (int k = 0; k < 8; k++) s0[k] = bf * g;
                float s1[8]; for (int k = 0; k < 8; k++) s1[k] = k < 1 ? s0[k] : fmaf(rf, s0[k-1], s0[k]);
                float s2[8]; for (int k = 0; k < 8; k++) s2[k] = k < 2 ? s1[k] : fmaf(r2, s1[k-2], s1[k]);
                float s3[8]; for (int k = 0; k < 8; k++) s3[k] = k < 4 ? s2[k] : fmaf(r4, s2[k-4], s2[k]);
                for (int k = 0; k < 8; k++) y[blk + k] = fmaf(rp[k], yp, s3[k]);
                yp = y[blk + 7];
            }
            uint32_t ug = bits(g);
            printf("FMA-HS-8     g=%.9g: [0..15]=", g);
            for (int i = 0; i < 16; i++) printf("%d ", (int)bits(y[i]) - (int)ug);
            printf("\n");
        }
    }
    return 0;
}
