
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

void sweep_cmp(float fc, int is_hp, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    int d[5];
    // 0: f64 bilinear
    {
        double K = tan(PId * fc / 48000.0), K2 = K*K, c[10];
        for (int k = 0; k < 2; k++) {
            double s = 2.0 * sin(PId * (2*k+1) / 8.0), a0 = 1 + s*K + K2;
            double b0 = (is_hp ? 1.0 : K2) / a0;
            c[k*5+0]=b0; c[k*5+1]=(is_hp?-2:2)*b0; c[k*5+2]=b0;
            c[k*5+3]=2*(K2-1)/a0; c[k*5+4]=(1-s*K+K2)/a0;
        }
        d[0] = run2_cmp(c, ref, 512);
    }
    // 1: f32 RBJ (w = 2*PIf*fc/48000)
    {
        float w = 2.0f * PIf * fc / 48000.0f, cw = cosf(w), sw = sinf(w);
        double c[10];
        for (int k = 0; k < 2; k++) {
            float alpha = sw * sinf(PIf * (2*k+1) / 8.0f), a0 = 1.0f + alpha;
            float b0 = (is_hp ? (1.0f+cw) : (1.0f-cw)) * 0.5f / a0;
            c[k*5+0]=b0; c[k*5+1]=(is_hp?-2:2)*b0; c[k*5+2]=b0;
            c[k*5+3]=(-2.0f*cw)/a0; c[k*5+4]=(1.0f-alpha)/a0;
        }
        d[1] = run2_cmp(c, ref, 512);
    }
    // 2: f32 K=tanf(PIf*fc/48000) bilinear
    {
        float K = tanf(PIf * fc / 48000.0f), K2 = K*K;
        double c[10];
        for (int k = 0; k < 2; k++) {
            float s = 2.0f * sinf(PIf * (2*k+1) / 8.0f), a0 = 1.0f + s*K + K2;
            float b0 = (is_hp ? 1.0f : K2) / a0;
            c[k*5+0]=b0; c[k*5+1]=(is_hp?-2:2)*b0; c[k*5+2]=b0;
            c[k*5+3]=2.0f*(K2-1.0f)/a0; c[k*5+4]=(1.0f-s*K+K2)/a0;
        }
        d[2] = run2_cmp(c, ref, 512);
    }
    // 3: f32 K=tanf(PIf*fc/48000) bilinear -> b0 = ((1+-a1)+a2)*0.25f
    {
        float K = tanf(PIf * fc / 48000.0f), K2 = K*K;
        double c[10];
        for (int k = 0; k < 2; k++) {
            float s = 2.0f * sinf(PIf * (2*k+1) / 8.0f), a0 = 1.0f + s*K + K2;
            float a1 = 2.0f*(K2-1.0f)/a0, a2 = (1.0f-s*K+K2)/a0;
            float b0 = (is_hp ? ((1.0f-a1)+a2) : ((1.0f+a1)+a2)) * 0.25f;
            c[k*5+0]=b0; c[k*5+1]=(is_hp?-2:2)*b0; c[k*5+2]=b0;
            c[k*5+3]=a1; c[k*5+4]=a2;
        }
        d[3] = run2_cmp(c, ref, 512);
    }
    // 4: f32 pole-bilinear z=(1+p)/(1-p) with K=tanf -> b0=((1+-a1)+a2)*0.25f
    {
        float K = tanf(PIf * fc / 48000.0f);
        double c[10];
        for (int k = 0; k < 2; k++) {
            float th = PIf * (2*k+1) / 8.0f;
            float pr = -K*sinf(th), pi = K*cosf(th);
            float den = (1.0f-pr)*(1.0f-pr) + pi*pi;
            float zr = (1.0f - pr*pr - pi*pi)/den, zi = 2.0f*pi/den;
            float a1 = -2.0f*zr, a2 = zr*zr + zi*zi;
            float b0 = (is_hp ? ((1.0f-a1)+a2) : ((1.0f+a1)+a2)) * 0.25f;
            c[k*5+0]=b0; c[k*5+1]=(is_hp?-2:2)*b0; c[k*5+2]=b0;
            c[k*5+3]=a1; c[k*5+4]=a2;
        }
        d[4] = run2_cmp(c, ref, 512);
    }
    printf("%s fc=%7.1f | f64=%3d | RBJ=%3d | tanf=%3d | tanf+sum=%3d | pole+sum=%3d\n",
           is_hp?"HP":"LP", fc, d[0], d[1], d[2], d[3], d[4]);
}
