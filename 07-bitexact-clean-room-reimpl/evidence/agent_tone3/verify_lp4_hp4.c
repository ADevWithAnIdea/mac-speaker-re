#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static void run2(double c[10], float out[512]) {
    double c4[40];
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int k = 0; k < 5; k++)
                c4[s*20 + ch*5 + k] = c[s*5 + k];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { out, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(setup);
}

void verify_butter4(float f0, int is_hp, const float *ref, const char *label) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    for (int mode = 0; mode < 4; mode++) {
        double c[10];
        for (int s = 0; s < 2; s++) {
            float a1, a2;
            if (mode == 0) { // f64 poles -> f32 -> DC/Nyq gain from f32 (1+a2)+a1!
                double K = tan(PId * (double)f0 / 48000.0);
                double cs = 2.0 * sin((2*s + 1) * PId / 8.0);
                double d = 1.0 + cs*K + K*K;
                a1 = (float)(2.0*(K*K - 1.0) / d);
                a2 = (float)((1.0 - cs*K + K*K) / d);
            } else if (mode == 1) { // f32 bilinear poles
                float K = tanf(PIf * f0 / 48000.0f);
                float cs = 2.0f * sinf((2*s + 1) * PIf / 8.0f);
                float K2 = K*K, d = 1.0f + cs*K + K2;
                a1 = 2.0f*(K2 - 1.0f) / d;
                a2 = (1.0f - cs*K + K2) / d;
            } else if (mode == 2) { // f32 complex pole bilinear: s_p = K * (-sin + j*cos), z_p = (1 + s_p)/(1 - s_p)
                float K = tanf(PIf * f0 / 48000.0f);
                float th = (2*s + 1) * PIf / 8.0f;
                float sr = -K * sinf(th), si = K * cosf(th);
                float dr = 1.0f - sr, di = -si;
                float den = dr*dr + di*di;
                float pr = ((1.0f + sr)*dr + si*di) / den;
                float pi = (si*dr - (1.0f + sr)*di) / den;
                a1 = -2.0f * pr;
                a2 = pr*pr + pi*pi;
            } else { // f64 complex pole bilinear -> f32 pr, pi -> f32 a1, a2
                double K = tan(PId * (double)f0 / 48000.0);
                double th = (2*s + 1) * PId / 8.0;
                double sr = -K * sin(th), si = K * cos(th);
                double dr = 1.0 - sr, di = -si, den = dr*dr + di*di;
                float pr = (float)(((1.0 + sr)*dr + si*di) / den);
                float pi = (float)((si*dr - (1.0 + sr)*di) / den);
                a1 = -2.0f * pr;
                a2 = pr*pr + pi*pi;
            }
            float b0 = is_hp ? (((1.0f + a2) - a1) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            float b2 = b0;
            c[s*5+0]=b0; c[s*5+1]=b1; c[s*5+2]=b2; c[s*5+3]=a1; c[s*5+4]=a2;
        }
        float out[512];
        run2(c, out);
        int diffs = 0, maxu = 0;
        for (int i = 0; i < 512; i++) {
            int u = abs(ulpd(out[i], ref[i]));
            if (u) diffs++;
            if (u > maxu) maxu = u;
        }
        printf("%s mode=%d: diffs=%3d/512 max_ulp=%3d | h[0] ulp=%+d\n", label, mode, diffs, maxu, ulpd(out[0], ref[0]));
    }
}
