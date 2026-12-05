
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int run2_cmp(const double c[10], const float *ref, size_t n) {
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
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

int test_rbj_b4(float fc, int is_hp, int wm, int qm, int dm, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    float w;
    if (wm == 0) w = 2.0f * PIf * fc / 48000.0f;
    else if (wm == 1) w = 2.0f * PIf * (fc / 48000.0f);
    else if (wm == 2) w = (2.0f * PIf / 48000.0f) * fc;
    else w = (float)(2.0 * 3.14159265358979323846 * (double)fc / 48000.0);
    float cw = cosf(w), sw = sinf(w);
    double c[10];
    for (int k = 0; k < 2; k++) {
        float alpha;
        if (qm == 0) alpha = sw * sinf(PIf * (float)(2*k+1) / 8.0f);
        else if (qm == 1) alpha = sw * cosf(PIf * (float)(3-2*k) / 8.0f);
        else if (qm == 2) {
            float Q = 1.0f / (2.0f * sinf(PIf * (float)(2*k+1) / 8.0f));
            alpha = sw / (2.0f * Q);
        } else if (qm == 3) {
            float Q = -0.5f / cosf(PIf * (float)(2*k+5) / 8.0f);
            alpha = sw / (2.0f * Q);
        } else {
            // standard Butterworth Q = 1/(2*cos(pi*(2k+1)/(2N))) for k=0,1 -> cos(pi/8)=0.92388 -> Q=0.5412, cos(3pi/8)=0.38268 -> Q=1.30656
            // Note our k=0 is Q=1.30656 (sin(pi/8)=cos(3pi/8))!
            float Q = (k == 0) ? (float)(0.5 / sin(3.14159265358979323846 / 8.0))
                               : (float)(0.5 / sin(3.0 * 3.14159265358979323846 / 8.0));
            alpha = sw / (2.0f * Q);
        }
        float a0 = 1.0f + alpha;
        float b1_raw = is_hp ? -(1.0f + cw) : (1.0f - cw);
        float b0_raw = (is_hp ? (1.0f + cw) : (1.0f - cw)) * 0.5f;
        float a1_raw = -2.0f * cw;
        float a2_raw = 1.0f - alpha;
        float b0, b1, b2, a1, a2;
        if (dm == 0) {
            b0 = b0_raw / a0; b1 = b1_raw / a0; b2 = b0; a1 = a1_raw / a0; a2 = a2_raw / a0;
        } else if (dm == 1) {
            float ia0 = 1.0f / a0;
            b0 = b0_raw * ia0; b1 = b1_raw * ia0; b2 = b0; a1 = a1_raw * ia0; a2 = a2_raw * ia0;
        } else {
            // 1 - cos(w) -> half angle? No: b0 = (1 - cw) / (2.0f * a0)
            b0 = (is_hp ? (1.0f + cw) : (1.0f - cw)) / (2.0f * a0);
            b1 = b1_raw / a0; b2 = b0; a1 = a1_raw / a0; a2 = a2_raw / a0;
        }
        c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b2; c[k*5+3] = a1; c[k*5+4] = a2;
    }
    return run2_cmp(c, ref, 512);
}
