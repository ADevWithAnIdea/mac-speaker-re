
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int run2_cmp(const double c[10], const float *ref, size_t n, uint32_t *b0_out) {
    double c4[40];
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = c[s*5 + j];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    vDSP_biquadm_DestroySetup(setup);
    memcpy(b0_out, &o0[0], 4);
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

void test_k_forms(float fc, int is_hp, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    uint32_t ref0; memcpy(&ref0, &ref[0], 4);

    // Form 0: K = (1-cw)/sinf(w), w = 2*PIf*(fc/48000)
    // Form 1: K = (1-cw)/sinf(w), w = 2*PIf*fc/48000
    // Form 2: K2 = (1-cw)/(1+cw), K = sqrtf(K2), w = 2*PIf*(fc/48000)
    // Form 3: K2 = (1-cw)/(1+cw), K = sqrtf(K2), w = 2*PIf*fc/48000
    // Form 4: K = sinf(w)/(1+cw), w = 2*PIf*(fc/48000)
    // Form 5: K = tanf(PIf*fc/48000) -> Wait: what about 3-point matching for Butter4?! No, Butter4 has exact z=-1 zeros!
    // Form 6: What about bilinear with complex poles z = (1+p)/(1-p) using K = (1-cw)/sinf(w)?
    for (int f = 0; f < 6; f++) {
        float w = (f % 2 == 0) ? (2.0f * PIf * (fc / 48000.0f)) : (2.0f * PIf * fc / 48000.0f);
        float cw = cosf(w), sw = sinf(w);
        float K, K2;
        if (f < 2) { K = (1.0f - cw) / sw; K2 = K * K; }
        else if (f < 4) { K2 = (1.0f - cw) / (1.0f + cw); K = sqrtf(K2); }
        else { K = sw / (1.0f + cw); K2 = K * K; }
        double c[10];
        for (int k = 0; k < 2; k++) {
            float d = 2.0f * sinf(PIf * (float)(2*k+1) / 8.0f);
            float a0 = 1.0f + d*K + K2;
            float b0 = (is_hp ? 1.0f : K2) / a0;
            c[k*5+0] = b0; c[k*5+1] = (is_hp ? -2.0f : 2.0f) * b0; c[k*5+2] = b0;
            c[k*5+3] = 2.0f * (K2 - 1.0f) / a0; c[k*5+4] = (1.0f - d*K + K2) / a0;
        }
        uint32_t o0;
        int diffs = run2_cmp(c, ref, 512, &o0);
        printf("  f=%d: diffs=%3d b0_ulp=%+4d\n", f, diffs, (int)o0 - (int)ref0);
    }
}
