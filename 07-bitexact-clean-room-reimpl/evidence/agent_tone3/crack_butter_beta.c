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

int main(int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "";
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

    for (int wm = 0; wm < 8; wm++) {
        for (int dm = 0; dm < 8; dm++) {
            for (int bm = 0; bm < 10; bm++) {
                int ex1 = 0, ex2 = 0, tot = 0;
                int u1[13], u2[13];
                for (int i = 0; i < 13; i++) {
                    float f = C[i].f0; int N = C[i].N, k = C[i].k;
                    float cw, sw;
                    if (wm == 0) {
                        double w0 = 2.0 * (double)PIf * (double)f / 48000.0;
                        cw = (float)cos(w0); sw = (float)sin(w0);
                    } else if (wm == 1) {
                        double w0 = 2.0 * PId * (double)f / 48000.0;
                        cw = (float)cos(w0); sw = (float)sin(w0);
                    } else if (wm == 2) {
                        float w0 = 2.0f * PIf * f / 48000.0f;
                        cw = cosf(w0); sw = sinf(w0);
                    } else if (wm == 3) {
                        float w0 = 2.0f * PIf * (f / 48000.0f);
                        cw = cosf(w0); sw = sinf(w0);
                    } else if (wm == 4) {
                        double w0 = (double)(2.0f * PIf * f / 48000.0f);
                        cw = (float)cos(w0); sw = (float)sin(w0);
                    } else if (wm == 5) {
                        double w0 = (double)(2.0f * PIf * (f / 48000.0f));
                        cw = (float)cos(w0); sw = (float)sin(w0);
                    } else if (wm == 6) {
                        float w0 = (float)(2.0 * PId * (double)f / 48000.0);
                        cw = cosf(w0); sw = sinf(w0);
                    } else {
                        double w0 = (double)(float)(2.0 * PId * (double)f / 48000.0);
                        cw = (float)cos(w0); sw = (float)sin(w0);
                    }

                    /* sp = 0.5 * d = sin((2k+1)*pi/(2N)) */
                    float sp;
                    if (dm == 0) sp = (float)sin((2*k + 1) * PId / (2.0 * N));
                    else if (dm == 1) sp = sinf((2*k + 1) * PIf / (2.0f * N));
                    else if (dm == 2) sp = (float)cos((N - 1 - 2*k) * PId / (2.0 * N));
                    else if (dm == 3) sp = cosf((N - 1 - 2*k) * PIf / (2.0f * N));
                    else if (dm == 4) sp = (float)sin((2*k + 1) * (double)PIf / (2.0 * N));
                    else if (dm == 5) sp = (float)cos((N - 1 - 2*k) * (double)PIf / (2.0 * N));
                    else if (dm == 6) sp = 0.5f * (float)(2.0 * sin((2*k + 1) * PId / (2.0 * N)));
                    else sp = 0.5f / (float)(1.0 / (2.0 * sin((2*k + 1) * PId / (2.0 * N))));

                    float a1 = 0, a2 = 0;
                    if (bm == 0) {
                        /* standard Pirkle/Mitra: t = sp * sw; beta = 0.5*(1-t)/(1+t); gamma = (0.5+beta)*cw */
                        float t = sp * sw;
                        float beta = 0.5f * (1.0f - t) / (1.0f + t);
                        float gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (bm == 1) {
                        /* t in double, beta in float */
                        float t = (float)((double)sp * (double)sw);
                        float beta = 0.5f * (1.0f - t) / (1.0f + t);
                        float gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (bm == 2) {
                        /* beta = (1-t)/(2*(1+t)) */
                        float t = sp * sw;
                        float beta = (1.0f - t) / (2.0f * (1.0f + t));
                        float gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (bm == 3) {
                        /* beta in f64 from f32 t? */
                        float t = sp * sw;
                        float beta = (float)(0.5 * (1.0 - (double)t) / (1.0 + (double)t));
                        float gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (bm == 4) {
                        /* a2 = (1-t)/(1+t) directly, a1 = -(1+a2)*cw !! */
                        float t = sp * sw;
                        a2 = (1.0f - t) / (1.0f + t);
                        a1 = -(1.0f + a2) * cw;
                    } else if (bm == 5) {
                        /* beta = 0.5 * ((1-t)/(1+t)), a1 = -2*(0.5+beta)*cw = -(1+a2)*cw */
                        float t = sp * sw;
                        float a2_tmp = (1.0f - t) / (1.0f + t);
                        a2 = a2_tmp;
                        a1 = -2.0f * (0.5f + 0.5f * a2_tmp) * cw;
                    } else if (bm == 6) {
                        /* Dattorro / Hal Chamberlin / AudioToolbox:
                           Wait: what if t = (d/2)*sw where d = 2*sp (same), OR 1/(1+t) inv? */
                        float t = sp * sw;
                        float inv = 1.0f / (1.0f + t);
                        float beta = 0.5f * (1.0f - t) * inv;
                        float gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (bm == 7) {
                        /* Wait: what if t = (float)(sin(w0)*sin(phi)) in DOUBLE, then a2=(1-t)/(1+t) in f32?! */
                        double w0 = (wm == 0) ? (2.0 * (double)PIf * (double)f / 48000.0)
                                  : (wm == 1) ? (2.0 * PId * (double)f / 48000.0)
                                              : (double)(2.0f * PIf * f / 48000.0f);
                        float t = (float)(sin(w0) * sin((2*k + 1) * PId / (2.0 * N)));
                        a2 = (1.0f - t) / (1.0f + t);
                        a1 = -(1.0f + a2) * cw;
                    } else if (bm == 8) {
                        /* f64 t, f32 a2 = (float)((1-t)/(1+t)), f32 a1 = -(1+a2)*cw */
                        double w0 = (wm == 0) ? (2.0 * (double)PIf * (double)f / 48000.0)
                                  : (wm == 1) ? (2.0 * PId * (double)f / 48000.0)
                                              : (double)(2.0f * PIf * f / 48000.0f);
                        double t = sin(w0) * sin((2*k + 1) * PId / (2.0 * N));
                        a2 = (float)((1.0 - t) / (1.0 + t));
                        a1 = -(1.0f + a2) * cw;
                    } else {
                        /* f64 tan -> beta = 0.5*(1 - c*K/(1+K^2))/(1 + c*K/(1+K^2))? No,
                           what about f32 K2? Wait: t = (2*K / (1+K^2)) * sp */
                        double w = (wm == 0) ? ((double)PIf * (double)f / 48000.0)
                                             : (PId * (double)f / 48000.0);
                        double K = tan(w);
                        float t = (float)((2.0 * K / (1.0 + K*K)) * sin((2*k + 1) * PId / (2.0 * N)));
                        float cwf = (float)((1.0 - K*K) / (1.0 + K*K));
                        a2 = (1.0f - t) / (1.0f + t);
                        a1 = -(1.0f + a2) * cwf;
                    }

                    u1[i] = ulpd(a1, C[i].a1);
                    u2[i] = ulpd(a2, C[i].a2);
                    if (u1[i] == 0) ex1++;
                    if (u2[i] == 0) ex2++;
                    if (i != 6) tot += abs(u1[i]) + abs(u2[i]);
                    else tot += (abs(u1[i]) > 20 ? 20 : abs(u1[i])) + abs(u2[i]);
                }
                if (tot <= 4) {
                    printf("[%s] wm=%d dm=%d bm=%d: ex=%2d,%2d tot=%2d | ", tag, wm, dm, bm, ex1, ex2, tot);
                    for (int i = 0; i < 13; i++) if (u1[i] || u2[i]) printf("%s(%d,%d) ", C[i].nm, u1[i], u2[i]);
                    printf("\n");
                }
            }
        }
    }
    return 0;
}
