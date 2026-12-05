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
    double Kl = tan((double)PIf * 2495.068603515625 / 48000.0);
    double Kh = tan((double)PIf * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);

    BCase C[13] = {
        {   100.0f, 2, 0, -1.981488466f, 0.981658220f, "LP2_100" },
        {  1000.0f, 2, 0, -1.815341115f, 0.831005573f, "LP2_1k"  },
        {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f, "LP2_2495" },
        {  4000.0f, 2, 0, -1.279632330f, 0.477592230f, "LP2_4k"  },
        {  6000.0f, 2, 0, -0.942809045f, 0.333333343f, "LP2_6k"  },
        {  8000.0f, 2, 0, -0.620204031f, 0.240408197f, "LP2_8k"  },
        { 12000.0f, 2, 0,  5.1211079e-8f, 0.171572879f, "LP2_12k" },
        { 16000.0f, 2, 0,  0.620204151f, 0.240408212f, "LP2_16k" },
        {    90.0f, 3, 0, -1.988150239f, 0.988288224f, "HP3_90"  },
        {  2495.068603515625f, 4, 0, (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f), "LP4_s0" },
        {  2495.068603515625f, 4, 1, (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)), "LP4_s1" },
        {    76.265411376953125f, 4, 0, (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)), "HP4_s0" },
        {    76.265411376953125f, 4, 1, (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)), "HP4_s1" },
    };

    /* Test RBJ sinf/cosf, tanf, double K, etc. */
    for (int m = 0; m < 14; m++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        int u1[13], u2[13];
        const char *nm = "";
        for (int i = 0; i < 13; i++) {
            float f = C[i].f0; int N = C[i].N, k = C[i].k;
            float a1 = 0, a2 = 0;
            if (m == 0) {
                nm = "RBJ f32: w0=2*PIf*f/fs, sinf/cosf, c=2*sinf((2k+1)*PIf/(2N))";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1) * PIf / (2.0f * N));
                float d = 1.0f + alpha;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 1) {
                nm = "RBJ f32 invd: w0=2*PIf*f/fs, sinf/cosf";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1) * PIf / (2.0f * N));
                float invd = 1.0f / (1.0f + alpha);
                a1 = (-2.0f * cw) * invd;
                a2 = (1.0f - alpha) * invd;
            } else if (m == 2) {
                nm = "RBJ f32: w0=2*PIf*(f/fs), alpha=sw/(2*Q), Q=1/(2*sin)";
                float w0 = 2.0f * PIf * (f / 48000.0f);
                float sw = sinf(w0), cw = cosf(w0);
                float Q = 1.0f / (2.0f * sinf((2*k+1) * PIf / (2.0f * N)));
                float alpha = sw / (2.0f * Q);
                float d = 1.0f + alpha;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 3) {
                nm = "RBJ f64: w0=(double)(2*PIf*f/fs), sin/cos";
                double w0 = (double)(2.0f * PIf * f / 48000.0f);
                double sw = sin(w0), cw = cos(w0);
                double alpha = sw * sin((2*k+1) * PId / (2.0 * N));
                double d = 1.0 + alpha;
                a1 = (float)((-2.0 * cw) / d);
                a2 = (float)((1.0 - alpha) / d);
            } else if (m == 4) {
                nm = "RBJ f64: w0=2*(double)PIf*f/fs, sin/cos";
                double w0 = 2.0 * (double)PIf * (double)f / 48000.0;
                double sw = sin(w0), cw = cos(w0);
                double alpha = sw * sin((2*k+1) * PId / (2.0 * N));
                double d = 1.0 + alpha;
                a1 = (float)((-2.0 * cw) / d);
                a2 = (float)((1.0 - alpha) / d);
            } else if (m == 5) {
                nm = "RBJ f32: w0=(float)(2*PId*f/fs), sinf/cosf";
                float w0 = (float)(2.0 * PId * (double)f / 48000.0);
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * sinf((2*k+1) * PIf / (2.0f * N));
                float d = 1.0f + alpha;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 6) {
                nm = "RBJ f32: w0=2*PIf*f/fs, cosf((N-1-2k)*PIf/(2N))";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * cosf((N - 1 - 2*k) * PIf / (2.0f * N));
                float d = 1.0f + alpha;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - alpha) / d;
            } else if (m == 7) {
                nm = "tanf f32: K=tanf(PIf*f/fs), c=2*sinf(...)";
                float K = tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1) * PIf / (2.0f * N));
                float d = 1.0f + c*K + K*K;
                a1 = 2.0f * (K*K - 1.0f) / d;
                a2 = (1.0f - c*K + K*K) / d;
            } else if (m == 8) {
                nm = "cotf f32: g=1/tanf(PIf*f/fs), c=2*sinf(...)";
                float g = 1.0f / tanf(PIf * f / 48000.0f);
                float c = 2.0f * sinf((2*k+1) * PIf / (2.0f * N));
                float d = g*g + c*g + 1.0f;
                a1 = 2.0f * (1.0f - g*g) / d;
                a2 = (g*g - c*g + 1.0f) / d;
            } else if (m == 9) {
                nm = "cotf f32: g=cosf(w)/sinf(w), w=PIf*f/fs";
                float w = PIf * f / 48000.0f;
                float g = cosf(w) / sinf(w);
                float c = 2.0f * sinf((2*k+1) * PIf / (2.0f * N));
                float d = g*g + c*g + 1.0f;
                a1 = 2.0f * (1.0f - g*g) / d;
                a2 = (g*g - c*g + 1.0f) / d;
            } else if (m == 10) {
                nm = "K=tan(PId*f/fs) f64 (EXACT PId!)";
                double K = tan(PId * (double)f / 48000.0);
                double c = 2.0 * sin((2*k+1) * PId / (2.0 * N));
                double d = 1.0 + c*K + K*K;
                a1 = (float)(2.0 * (K*K - 1.0) / d);
                a2 = (float)((1.0 - c*K + K*K) / d);
            } else if (m == 11) {
                nm = "RBJ f64: w0=2*PId*f/fs (EXACT PId!)";
                double w0 = 2.0 * PId * (double)f / 48000.0;
                double sw = sin(w0), cw = cos(w0);
                double alpha = sw * sin((2*k+1) * PId / (2.0 * N));
                double d = 1.0 + alpha;
                a1 = (float)((-2.0 * cw) / d);
                a2 = (float)((1.0 - alpha) / d);
            } else if (m == 12) {
                nm = "sinf/cosf f32: w=PIf*f/fs, s=sinf(w), c_=cosf(w), d=1+2*sin*s*c_";
                float w = PIf * f / 48000.0f;
                float sw = sinf(w), cw = cosf(w);
                float bk = sinf((2*k+1) * PIf / (2.0f * N));
                float two_sc = 2.0f * bk * sw * cw;
                float d = 1.0f + two_sc;
                a1 = 2.0f * (sw*sw - cw*cw) / d;
                a2 = (1.0f - two_sc) / d;
            } else if (m == 13) {
                nm = "RBJ f32: w0=(float)(2*PIf*(double)f/48000.0), sinf/cosf, f64 alpha";
                float w0 = (float)(2.0 * (double)PIf * (double)f / 48000.0);
                float sw = sinf(w0), cw = cosf(w0);
                float alpha = sw * (float)sin((2*k+1) * PId / (2.0 * N));
                float d = 1.0f + alpha;
                a1 = (-2.0f * cw) / d;
                a2 = (1.0f - alpha) / d;
            }
            u1[i] = ulpd(a1, C[i].a1);
            u2[i] = ulpd(a2, C[i].a2);
            if (u1[i] == 0) ex1++;
            if (u2[i] == 0) ex2++;
            if (i != 6) tot += abs(u1[i]) + abs(u2[i]);
            else tot += (abs(u1[i]) > 10 ? 10 : abs(u1[i])) + abs(u2[i]);
        }
        printf("m=%2d ex=%2d/13,%2d/13 tot=%3d | %s\n", m, ex1, ex2, tot, nm);
        printf("     diffs:");
        for (int i = 0; i < 13; i++) printf(" %s(%d,%d)", C[i].nm, u1[i], u2[i]);
        printf("\n");
    }
    return 0;
}
