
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

// Test exact Butter4 formulas (including analog s-plane bilinear from poles, RBJ, tanf, cosf/sinf, etc.)
// with ((1+-a1)+a2)/4 AND direct b0!
void test_all_b4(float fc, int is_hp, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    // Try 12 clean C formulas for Butter4!
    for (int m = 0; m < 12; m++) {
        double c[10];
        for (int k = 0; k < 2; k++) {
            float a1 = 0, a2 = 0, b0 = 0;
            if (m == 0) { // f32 K=tanf(PIf*(fc/48000)), d=2*sinf(PIf*(2k+1)/8), direct b0
                float K = tanf(PIf * (fc / 48000.0f));
                float d = 2.0f * sinf(PIf * (float)(2*k+1) / 8.0f);
                float a0 = 1.0f + d*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / a0;
                a2 = (1.0f - d*K + K*K) / a0;
                b0 = (is_hp ? 1.0f : K*K) / a0;
            } else if (m == 1) { // Same as m=0, b0 = ((1+-a1)+a2)*0.25f!
                float K = tanf(PIf * (fc / 48000.0f));
                float d = 2.0f * sinf(PIf * (float)(2*k+1) / 8.0f);
                float a0 = 1.0f + d*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / a0;
                a2 = (1.0f - d*K + K*K) / a0;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 2) { // f32 C=1/tanf(PIf*(fc/48000)), b0=((1+-a1)+a2)*0.25f
                float C = 1.0f / tanf(PIf * (fc / 48000.0f));
                float d = 2.0f * sinf(PIf * (float)(2*k+1) / 8.0f);
                float a0 = 1.0f + d*C + C*C;
                a1 = 2.0f * (1.0f - C*C) / a0;
                a2 = (1.0f - d*C + C*C) / a0;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 3) { // f32 RBJ w=2*PIf*(fc/48000), b0=((1+-a1)+a2)*0.25f
                float w = 2.0f * PIf * (fc / 48000.0f);
                float cw = cosf(w), sw = sinf(w);
                float alpha = sw * sinf(PIf * (float)(2*k+1) / 8.0f);
                float a0 = 1.0f + alpha;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 4) { // f32 RBJ w=2*PIf*(fc/48000), direct b0=(1-+cw)/(2*a0)
                float w = 2.0f * PIf * (fc / 48000.0f);
                float cw = cosf(w), sw = sinf(w);
                float alpha = sw * sinf(PIf * (float)(2*k+1) / 8.0f);
                float a0 = 1.0f + alpha;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
                b0 = (is_hp ? (1.0f + cw) : (1.0f - cw)) * 0.5f / a0;
            } else if (m == 5) { // f32 RBJ with cos(pi*(2k+1)/8) in f64? No: Q = 1/(2*sin(pi*(2k+1)/8)), alpha = sw/(2*Q)
                float w = 2.0f * PIf * (fc / 48000.0f);
                float cw = cosf(w), sw = sinf(w);
                float Q = 0.5f / sinf(PIf * (float)(2*k+1) / 8.0f);
                float alpha = sw / (2.0f * Q);
                float a0 = 1.0f + alpha;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
                b0 = (is_hp ? (1.0f + cw) : (1.0f - cw)) * 0.5f / a0;
            } else if (m == 6) { // Same as m=5, b0 = ((1+-a1)+a2)*0.25f
                float w = 2.0f * PIf * (fc / 48000.0f);
                float cw = cosf(w), sw = sinf(w);
                float Q = 0.5f / sinf(PIf * (float)(2*k+1) / 8.0f);
                float alpha = sw / (2.0f * Q);
                float a0 = 1.0f + alpha;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 7) { // f64 RBJ -> f32 a1,a2 -> f32 ((1+-a1)+a2)*0.25f
                double w = 2.0 * PId * (double)fc / 48000.0;
                double cw = cos(w), sw = sin(w);
                double alpha = sw * sin(PId * (2*k+1) / 8.0);
                double a0 = 1.0 + alpha;
                a1 = (float)((-2.0 * cw) / a0);
                a2 = (float)((1.0 - alpha) / a0);
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 8) { // f32 K=tanf(PIf*fc/48000.0f), d=2*cosf(PIf*(3-2k)/8), a0 = 1+d*K+K*K, direct b0
                float K = tanf(PIf * fc / 48000.0f);
                float d = 2.0f * cosf(PIf * (float)(3 - 2*k) / 8.0f);
                float a0 = 1.0f + d*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / a0;
                a2 = (1.0f - d*K + K*K) / a0;
                b0 = (is_hp ? 1.0f : K*K) / a0;
            } else if (m == 9) { // Same as m=8, b0 = ((1+-a1)+a2)*0.25f
                float K = tanf(PIf * fc / 48000.0f);
                float d = 2.0f * cosf(PIf * (float)(3 - 2*k) / 8.0f);
                float a0 = 1.0f + d*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / a0;
                a2 = (1.0f - d*K + K*K) / a0;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else if (m == 10) { // Analog pole bilinear in f32: s_p = K*(-sin(th) + j*cos(th)), z_p = (1+s_p)/(1-s_p)!
                float K = tanf(PIf * (fc / 48000.0f));
                float th = PIf * (float)(2*k+1) / 8.0f;
                float pr = -K * sinf(th), pi = K * cosf(th);
                float den = (1.0f - pr)*(1.0f - pr) + pi*pi;
                float zr = (1.0f - pr*pr - pi*pi) / den;
                float zi = (2.0f * pi) / den;
                a1 = -2.0f * zr;
                a2 = zr*zr + zi*zi;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            } else { // m == 11: Same as m=10, using 2*fs*tanf(PIf*fc/fs) and z = (2*fs + s)/(2*fs - s)!
                float tfs = 96000.0f;
                float wc = tfs * tanf(PIf * (fc / 48000.0f));
                float th = PIf * (float)(2*k+1) / 8.0f;
                float pr = -wc * sinf(th), pi = wc * cosf(th);
                float den = (tfs - pr)*(tfs - pr) + pi*pi;
                float zr = (tfs*tfs - pr*pr - pi*pi) / den;
                float zi = (2.0f * tfs * pi) / den;
                a1 = -2.0f * zr;
                a2 = zr*zr + zi*zi;
                b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            }
            c[k*5+0] = b0; c[k*5+1] = (is_hp ? -2.0f : 2.0f) * b0; c[k*5+2] = b0;
            c[k*5+3] = a1; c[k*5+4] = a2;
        }
        int d = run2_cmp(c, ref, 512);
        if (d < 50) printf("  m=%2d: diffs=%3d/512\n", m, d);
    }
}
