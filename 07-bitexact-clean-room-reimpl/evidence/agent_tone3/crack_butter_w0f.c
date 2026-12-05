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

typedef struct { float f0; int N, k; float a1, a2; const char *nm; } BCase;

int main(void) {
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    double Kl = tan(PId * 2495.068603515625 / 48000.0);
    double Kh = tan(PId * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);

    // 12 EXACT 0-ULP Butterworth sections!
    BCase C[12] = {
        {   100.0f, 2, 0, -1.981488466f, 0.981658220f, "LP2_100" },
        {  1000.0f, 2, 0, -1.815341115f, 0.831005573f, "LP2_1k"  },
        {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f, "LP2_2495" },
        {  4000.0f, 2, 0, -1.279632330f, 0.477592230f, "LP2_4k"  },
        {  6000.0f, 2, 0, -0.942809045f, 0.333333343f, "LP2_6k"  },
        {  8000.0f, 2, 0, -0.620204031f, 0.240408197f, "LP2_8k"  },
        { 16000.0f, 2, 0,  0.620204151f, 0.240408212f, "LP2_16k" },
        {    90.0f, 3, 0, -1.988150239f, 0.988288224f, "HP3_90"  },
        {  2495.068603515625f, 4, 0, (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f), "LP4_s0" },
        {  2495.068603515625f, 4, 1, (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)), "LP4_s1" },
        {    76.265411376953125f, 4, 0, (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)), "HP4_s0" },
        {    76.265411376953125f, 4, 1, (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)), "HP4_s1" },
    };

    // Test hypotheses where w0 or f/fs or pi is float32 -> double or float32!
    for (int m = 0; m < 16; m++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        printf("m=%2d: ", m);
        for (int i = 0; i < 12; i++) {
            float f = C[i].f0; int N = C[i].N, k = C[i].k;
            float a1 = 0, a2 = 0;
            if (m == 0) { // f64 baseline
                double K = tan(PId*f/48000.0), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 1) { // float w0 = 2*PIf*f/48000.0f, then double tan(0.5*w0)!
                float w0 = 2.0f * PIf * f / 48000.0f;
                double K = tan(0.5 * (double)w0), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 2) { // float w0 = 2*PIf*(f/48000.0f), then double tan(0.5*w0)
                float w0 = 2.0f * PIf * (f / 48000.0f);
                double K = tan(0.5 * (double)w0), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 3) { // float wf = PIf * f / 48000.0f, then double tan(wf)
                float wf = PIf * f / 48000.0f;
                double K = tan((double)wf), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 4) { // float w0 = 2*PIf*f/48000.0f -> double RBJ (sin/cos of float w0)
                float w0 = 2.0f * PIf * f / 48000.0f;
                double al = sin((double)w0) * sin((2*k+1)*PId/(2*N));
                double a0 = 1.0 + al;
                a1 = (float)(-2.0*cos((double)w0)/a0); a2 = (float)((1.0 - al)/a0);
            } else if (m == 5) { // float w0 = 2*PIf*f/48000.0f -> float RBJ (sinf/cosf)
                float w0 = 2.0f * PIf * f / 48000.0f;
                float al = sinf(w0) * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = (-2.0f*cosf(w0)/a0); a2 = ((1.0f - al)/a0);
            } else if (m == 6) { // double w0 = 2*PIf*(double)f/48000.0 (float PIf!)
                double K = tan((double)PIf * (double)f / 48000.0), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 7) { // double w0 = 2*PId*(float)(f/48000.0f)
                double K = tan(PId * (double)(f / 48000.0f)), c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 8) { // double w0, c = 2*cos(pi*(N-2k-1)/(2N)), float32 bilinear!
                float K = (float)tan(PId * (double)f / 48000.0);
                float c = (float)(2.0 * sin((2*k+1)*PId/(2*N)));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d; a2 = (1.0f - c*K + K*K)/d;
            } else if (m == 9) { // float K = tanf(PIf*f/48000.0f), float c, K2+c*K+1
                float K = tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float K2 = K*K; float d = K2 + c*K + 1.0f;
                a1 = 2.0f*(K2 - 1.0f)/d; a2 = (K2 - c*K + 1.0f)/d;
            } else if (m == 10) { // float32 cosf/sinf with w0=(float)(2*PId*f/48000.0)
                float w0 = (float)(2.0*PId*(double)f/48000.0);
                float al = sinf(w0) * sinf((2*k+1)*PIf/(2*N));
                float a0 = 1.0f + al;
                a1 = -2.0f*cosf(w0)/a0; a2 = (1.0f - al)/a0;
            } else if (m == 11) { // double: 2*fs*tan(pi*f/fs), analog poles in float32, bilinear in double!
                float K = tanf(PIf * f / 48000.0f);
                float th = (float)((2*k+1)*PId/(2*N));
                float pr = -K*sinf(th), pi_ = K*cosf(th);
                double den = (1.0-pr)*(1.0-pr) + (double)pi_*pi_;
                double zr = (1.0 - (double)pr*pr - (double)pi_*pi_)/den, zi = 2.0*pi_/den;
                a1 = (float)(-2.0*zr); a2 = (float)(zr*zr + zi*zi);
            } else if (m == 12) { // double: K = tan((double)(PIf * (f / 48000.0f))), c = (float)(2*sin)
                double K = tan((double)(PIf * (f / 48000.0f)));
                double c = (double)(2.0f * sinf((2*k+1)*PIf/(2*N)));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 13) { // double: K = tan((double)(PIf * f / 48000.0f)), c = (float)(2*sin)
                double K = tan((double)(PIf * f / 48000.0f));
                double c = (double)(2.0f * sinf((2*k+1)*PIf/(2*N)));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else if (m == 14) { // float32: K = 1 / tanf(PIf*(0.5f - f/48000.0f)) -> double bilinear
                float K = (float)(1.0 / tan(PId * (0.5 - (double)f/48000.0)));
                double c = 2*sin((2*k+1)*PId/(2*N));
                double d = 1+c*K+K*K; a1=(float)(2*(K*K-1)/d); a2=(float)((1-c*K+K*K)/d);
            } else { // float32: K = sinf(w0)/(1+cosf(w0))!
                float w0 = 2.0f * PIf * f / 48000.0f;
                float K = sinf(w0) / (1.0f + cosf(w0));
                float c = 2.0f * sinf((2*k+1)*PIf/(2*N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f*(K*K - 1.0f)/d; a2 = (1.0f - c*K + K*K)/d;
            }
            int d1 = ulpd(a1, C[i].a1), d2 = ulpd(a2, C[i].a2);
            if (!d1) ex1++; if (!d2) ex2++;
            tot += abs(d1) + abs(d2);
            printf("(%+d,%+d)", d1, d2);
        }
        printf(" | ex1=%2d/12 ex2=%2d/12 tot=%2d\n", ex1, ex2, tot);
    }
    return 0;
}
