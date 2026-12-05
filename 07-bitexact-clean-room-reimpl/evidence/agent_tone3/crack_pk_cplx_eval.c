#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { int c_mode, o_mode, h_mode, m_mode, ex0, ex1, ex2, tot, maxu; double corr; } Res;
static int cmp_res(const void *a, const void *b) { return ((const Res*)a)->tot - ((const Res*)b)->tot; }

int main(int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "";
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    /* Exact double reference for correlation */
    double err_ora[20];
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1 = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2 = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1 = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2 = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0, M1 = A1*H1, M2 = A2*H2;
        double B1 = M0 - 2*M1 + 2*M2, B2 = 2*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double W = 0.5*(s0 + sqrt(B1));
        err_ora[i] = (double)PK20[i].b0 - 0.5*(W + sqrt(W*W + B2));
    }

    Res R[4096]; int nr = 0;
    for (int c_mode = 0; c_mode < 4; c_mode++)
    for (int o_mode = 0; o_mode < 8; o_mode++)
    for (int h_mode = 0; h_mode < 6; h_mode++)
    for (int m_mode = 0; m_mode < 4; m_mode++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        double err_m[20];
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;

            /* cos/sin at w1=pi/3, w2=2*pi/3 */
            float c1, s1, c2, s2, c1_2, s1_2, c2_2, s2_2;
            if (c_mode == 0) {
                /* exact constants */
                c1 = 0.5f; s1 = s32; c1_2 = -0.5f; s1_2 = s32;
                c2 = -0.5f; s2 = s32; c2_2 = -0.5f; s2_2 = -s32;
            } else if (c_mode == 1) {
                /* cosf/sinf of PIf/3, 2*PIf/3, 4*PIf/3 */
                float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
                c1 = cosf(w1); s1 = sinf(w1); c1_2 = cosf(2*w1); s1_2 = sinf(2*w1);
                c2 = cosf(w2); s2 = sinf(w2); c2_2 = cosf(2*w2); s2_2 = sinf(2*w2);
            } else if (c_mode == 2) {
                /* cosf/sinf of (float)(PId/3), (float)(2*PId/3) */
                float w1 = (float)(PId / 3.0), w2 = (float)(2.0 * PId / 3.0);
                c1 = cosf(w1); s1 = sinf(w1); c1_2 = cosf(2*w1); s1_2 = sinf(2*w1);
                c2 = cosf(w2); s2 = sinf(w2); c2_2 = cosf(2*w2); s2_2 = sinf(2*w2);
            } else {
                /* z = exp(-j*w) -> z^2 = (c^2 - s^2) + j*(2*c*s) in float32! */
                float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
                c1 = cosf(w1); s1 = sinf(w1); c1_2 = c1*c1 - s1*s1; s1_2 = 2.0f*c1*s1;
                c2 = cosf(w2); s2 = sinf(w2); c2_2 = c2*c2 - s2*s2; s2_2 = 2.0f*c2*s2;
            }

            /* Evaluate A(e^{-jw}) = 1 + a1*e^{-jw} + a2*e^{-2jw} in various term orders! */
            float r1=0, i1=0, r2=0, i2=0;
            if (o_mode == 0) {
                /* (1 + a1*c1) + a2*c1_2, a1*s1 + a2*s1_2 */
                r1 = (1.0f + a1*c1) + a2*c1_2; i1 = a1*s1 + a2*s1_2;
                r2 = (1.0f + a1*c2) + a2*c2_2; i2 = a1*s2 + a2*s2_2;
            } else if (o_mode == 1) {
                /* 1 + (a1*c1 + a2*c1_2) */
                r1 = 1.0f + (a1*c1 + a2*c1_2); i1 = a1*s1 + a2*s1_2;
                r2 = 1.0f + (a1*c2 + a2*c2_2); i2 = a1*s2 + a2*s2_2;
            } else if (o_mode == 2) {
                /* (1 + a2*c1_2) + a1*c1 */
                r1 = (1.0f + a2*c1_2) + a1*c1; i1 = a1*s1 + a2*s1_2;
                r2 = (1.0f + a2*c2_2) + a1*c2; i2 = a1*s2 + a2*s2_2;
            } else if (o_mode == 3) {
                /* Horner: (z + a1)*z + a2 with z = c + j*s!
                   t_r = c + a1, t_i = s -> r = t_r*c - t_i*s + a2, i = t_r*s + t_i*c */
                float tr1 = c1 + a1, ti1 = s1;
                r1 = tr1*c1 - ti1*s1 + a2; i1 = tr1*s1 + ti1*c1;
                float tr2 = c2 + a1, ti2 = s2;
                r2 = tr2*c2 - ti2*s2 + a2; i2 = tr2*s2 + ti2*c2;
            } else if (o_mode == 4) {
                /* Horner inverse z: (a2*z + a1)*z + 1 */
                float tr1 = a2*c1 + a1, ti1 = a2*s1;
                r1 = tr1*c1 - ti1*s1 + 1.0f; i1 = tr1*s1 + ti1*c1;
                float tr2 = a2*c2 + a1, ti2 = a2*s2;
                r2 = tr2*c2 - ti2*s2 + 1.0f; i2 = tr2*s2 + ti2*c2;
            } else if (o_mode == 5) {
                /* 1 + a1*c1 + a2*c1_2 with NEGATED sin (-a1*s1 - a2*s1_2) */
                r1 = 1.0f + a1*c1 + a2*c1_2; i1 = -a1*s1 - a2*s1_2;
                r2 = 1.0f + a1*c2 + a2*c2_2; i2 = -a1*s2 - a2*s2_2;
            } else if (o_mode == 6) {
                /* (1 + a1*c1) + a2*c1_2 with factored s32*(a1+a2) */
                r1 = (1.0f + a1*c1) + a2*c1_2; i1 = s32*(a1 + a2);
                r2 = (1.0f + a1*c2) + a2*c2_2; i2 = s32*(a1 - a2);
            } else {
                /* z^2 + a1*z + a2 -> r = c1_2 + a1*c1 + a2, i = s1_2 + a1*s1 */
                r1 = (c1_2 + a1*c1) + a2; i1 = s1_2 + a1*s1;
                r2 = (c2_2 + a1*c2) + a2; i2 = s2_2 + a1*s2;
            }
            float A1f = r1*r1 + i1*i1;
            float A2f = r2*r2 + i2*i2;

            /* Analog |H_ana(w)| */
            float Gf = powf(10.0f, 0.05f * g), Af = sqrtf(Gf);
            float w0f = (h_mode < 3) ? (float)(2.0 * PId * (double)f0 / 48000.0) : (2.0f * PIf * f0 / 48000.0f);
            float w1f = PIf / 3.0f, w2f = 2.0f * PIf / 3.0f;
            float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
            float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
            float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
            float h1=0, h2=0;
            if (h_mode % 3 == 0) {
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (h_mode % 3 == 1) {
                h1 = sqrtf(d1*d1 + n1*n1) / sqrtf(d1*d1 + k1*k1);
                h2 = sqrtf(d2*d2 + n2*n2) / sqrtf(d2*d2 + k2*k2);
            } else {
                /* complex ratio via (w0*w0 - w*w) with G = powf(10, g/20), Qp = Q*A, Qz = Q/A */
                float Qz = Q / Af, Qp = Q * Af;
                float nn1 = w0f*w1f/Qz, kk1 = w0f*w1f/Qp;
                float nn2 = w0f*w2f/Qz, kk2 = w0f*w2f/Qp;
                h1 = sqrtf((d1*d1 + nn1*nn1)/(d1*d1 + kk1*kk1));
                h2 = sqrtf((d2*d2 + nn2*nn2)/(d2*d2 + kk2*kk2));
            }

            /* Combine A1f, h1 into M1d, M2d */
            double M1d=0, M2d=0;
            if (m_mode == 0) {
                M1d = (double)A1f * ((double)h1*(double)h1);
                M2d = (double)A2f * ((double)h2*(double)h2);
            } else if (m_mode == 1) {
                float m1 = sqrtf(A1f) * h1;
                float m2 = sqrtf(A2f) * h2;
                M1d = (double)m1 * (double)m1;
                M2d = (double)m2 * (double)m2;
            } else if (m_mode == 2) {
                float m1 = sqrtf(A1f) * h1;
                float m2 = sqrtf(A2f) * h2;
                M1d = (double)(m1 * m1);
                M2d = (double)(m2 * m2);
            } else {
                float hh1 = h1 * h1, hh2 = h2 * h2;
                M1d = (double)(A1f * hh1);
                M2d = (double)(A2f * hh2);
            }

            double s0d = 1.0 + (double)a1 + (double)a2, M0d = s0d*s0d;
            double B1d = M0d - 2.0*M1d + 2.0*M2d;
            double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
            double sB1 = sqrt(B1d), Wd = 0.5*(s0d + sB1), b1d = 0.5*(s0d - sB1);
            double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d)), b2d = Wd - b0d;

            float b0=(float)b0d, b1=(float)b1d, b2=(float)b2d;
            int u0 = ulpd(b0, PK20[i].b0), u1 = ulpd(b1, PK20[i].b1), u2 = ulpd(b2, PK20[i].b2);
            if (!u0) ex0++; if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
            err_m[i] = b0d - (double)PK20[i].b0 + err_ora[i];
        }
        double sx=0,sy=0,sxx=0,syy=0,sxy=0;
        for (int i=0;i<20;i++) { sx+=err_ora[i]; sy+=err_m[i]; }
        sx/=20; sy/=20;
        for (int i=0;i<20;i++) { double dx=err_ora[i]-sx, dy=err_m[i]-sy; sxx+=dx*dx; syy+=dy*dy; sxy+=dx*dy; }
        double corr = (sxx>0 && syy>0) ? sxy/sqrt(sxx*syy) : 0.0;
        R[nr++] = (Res){c_mode, o_mode, h_mode, m_mode, ex0, ex1, ex2, tot, maxu, corr};
    }
    qsort(R, nr, sizeof(Res), cmp_res);
    printf("=== TOP 20 [%s] ===\n", tag);
    for (int k = 0; k < 20; k++)
        printf("  #%2d: c=%d o=%d h=%d m=%d -> ex=(%2d,%2d,%2d) tot=%4d max=%2d corr=%+.4f\n",
               k+1, R[k].c_mode, R[k].o_mode, R[k].h_mode, R[k].m_mode,
               R[k].ex0, R[k].ex1, R[k].ex2, R[k].tot, R[k].maxu, R[k].corr);
    return 0;
}
