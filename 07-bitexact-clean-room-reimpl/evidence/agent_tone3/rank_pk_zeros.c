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

typedef struct { int hm, am, sm, ex0, ex1, ex2, tot, maxu; double corr_b2; } Res;
static int cmp_res(const void *a, const void *b) {
    return ((const Res*)a)->tot - ((const Res*)b)->tot;
}

int main(int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "";
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    /* First compute exact double reference B2_ex and oracle B2_ora for correlation */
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
        double B1 = M0 - 2*M1 + 2*M2;
        double B2 = 2*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double W = 0.5*(s0 + sqrt(B1));
        double b0_ex = 0.5*(W + sqrt(W*W + B2));
        err_ora[i] = (double)PK20[i].b0 - b0_ex;
    }

    Res R[2048]; int nr = 0;
    for (int hm = 0; hm < 16; hm++)
    for (int am = 0; am < 8; am++)
    for (int sm = 0; sm < 3; sm++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        double err_m[20];
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;
            float Gf = powf(10.0f, 0.05f * g), Af = sqrtf(Gf);
            double Gd = pow(10.0, (double)g/20.0), Ad = sqrt(Gd);
            float w0f = (float)(2.0 * PId * (double)f0 / 48000.0);
            float w0p = 2.0f * PIf * f0 / 48000.0f;
            float w1f = PIf / 3.0f, w2f = 2.0f * PIf / 3.0f;

            double H1sq = 1.0, H2sq = 1.0;
            if (hm == 0) {
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
                float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 1) {
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
                float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 2) {
                /* sqrtf(num)/sqrtf(den) (complex magnitude ratio!) */
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
                float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
                float h1 = sqrtf(d1*d1 + n1*n1) / sqrtf(d1*d1 + k1*k1);
                float h2 = sqrtf(d2*d2 + n2*n2) / sqrtf(d2*d2 + k2*k2);
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 3) {
                /* same with w0p = 2*PIf*f0/fs */
                float d1 = w0p*w0p - w1f*w1f, d2 = w0p*w0p - w2f*w2f;
                float n1 = w0p*w1f*Af/Q, k1 = w0p*w1f/(Q*Af);
                float n2 = w0p*w2f*Af/Q, k2 = w0p*w2f/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 4) {
                /* f0^2 - f^2 WITH sqrtf */
                float f1 = 8000.0f, f2 = 16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float n1 = f0*f1*Af/Q, k1 = f0*f1/(Q*Af);
                float n2 = f0*f2*Af/Q, k2 = f0*f2/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 5) {
                /* f0^2 - f^2 NO sqrtf */
                float f1 = 8000.0f, f2 = 16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float n1 = f0*f1*Af/Q, k1 = f0*f1/(Q*Af);
                float n2 = f0*f2*Af/Q, k2 = f0*f2/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 6) {
                /* u = f/f0 NO sqrtf */
                float u1 = 8000.0f/f0, u2 = 16000.0f/f0;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                float n1 = u1*Af/Q, k1 = u1/(Q*Af);
                float n2 = u2*Af/Q, k2 = u2/(Q*Af);
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hm == 7) {
                /* u = f/f0 WITH sqrtf */
                float u1 = 8000.0f/f0, u2 = 16000.0f/f0;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                float n1 = u1*Af/Q, k1 = u1/(Q*Af);
                float n2 = u2*Af/Q, k2 = u2/(Q*Af);
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 8) {
                /* exact f64! */
                double u1 = 8000.0/(double)f0, u2 = 16000.0/(double)f0;
                double d1 = 1.0 - u1*u1, d2 = 1.0 - u2*u2;
                H1sq = (d1*d1 + (u1*Ad/(double)Q)*(u1*Ad/(double)Q)) / (d1*d1 + (u1/((double)Q*Ad))*(u1/((double)Q*Ad)));
                H2sq = (d2*d2 + (u2*Ad/(double)Q)*(u2*Ad/(double)Q)) / (d2*d2 + (u2/((double)Q*Ad))*(u2/((double)Q*Ad)));
            } else if (hm == 9) {
                /* exact f64 with f32 Af! */
                double u1 = 8000.0/(double)f0, u2 = 16000.0/(double)f0;
                double d1 = 1.0 - u1*u1, d2 = 1.0 - u2*u2;
                H1sq = (d1*d1 + (u1*(double)Af/(double)Q)*(u1*(double)Af/(double)Q)) / (d1*d1 + (u1/((double)Q*(double)Af))*(u1/((double)Q*(double)Af)));
                H2sq = (d2*d2 + (u2*(double)Af/(double)Q)*(u2*(double)Af/(double)Q)) / (d2*d2 + (u2/((double)Q*(double)Af))*(u2/((double)Q*(double)Af)));
            } else if (hm == 10) {
                /* f32 1 + (G^2-1)/(1 + G*Q^2*(u - 1/u)^2) */
                float u1 = 8000.0f/f0, u2 = 16000.0f/f0;
                float x1 = u1 - 1.0f/u1, x2 = u2 - 1.0f/u2;
                H1sq = (double)(1.0f + (Gf*Gf - 1.0f)/(1.0f + Gf*Q*Q*x1*x1));
                H2sq = (double)(1.0f + (Gf*Gf - 1.0f)/(1.0f + Gf*Q*Q*x2*x2));
            } else if (hm == 11) {
                /* f32 (1 - u^2)^2 + (u/Qz)^2 with Qz = Q/Af, Qp = Q*Af */
                float u1 = 8000.0f/f0, u2 = 16000.0f/f0;
                float Qz = Q / Af, Qp = Q * Af;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                float h1 = sqrtf((d1*d1 + (u1/Qz)*(u1/Qz))/(d1*d1 + (u1/Qp)*(u1/Qp)));
                float h2 = sqrtf((d2*d2 + (u2/Qz)*(u2/Qz))/(d2*d2 + (u2/Qp)*(u2/Qp)));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            } else if (hm == 12) {
                /* f32 w1/w0 with Qz = Q/Af, Qp = Q*Af, NO sqrtf */
                float u1 = w1f/w0f, u2 = w2f/w0f;
                float Qz = Q / Af, Qp = Q * Af;
                float d1 = 1.0f - u1*u1, d2 = 1.0f - u2*u2;
                H1sq = (double)((d1*d1 + (u1/Qz)*(u1/Qz))/(d1*d1 + (u1/Qp)*(u1/Qp)));
                H2sq = (double)((d2*d2 + (u2/Qz)*(u2/Qz))/(d2*d2 + (u2/Qp)*(u2/Qp)));
            } else if (hm == 13) {
                /* f32 w0^2/w1^2 - 1 form: (1 - (w0/w)^2)^2 + (w0/(w*Qz))^2 */
                float r1 = w0f/w1f, r2 = w0f/w2f;
                float Qz = Q / Af, Qp = Q * Af;
                float d1 = 1.0f - r1*r1, d2 = 1.0f - r2*r2;
                H1sq = (double)((d1*d1 + (r1/Qz)*(r1/Qz))/(d1*d1 + (r1/Qp)*(r1/Qp)));
                H2sq = (double)((d2*d2 + (r2/Qz)*(r2/Qz))/(d2*d2 + (r2/Qp)*(r2/Qp)));
            } else if (hm == 14) {
                /* f32 complex norm squared: s = j*w1, H(s) = (s^2 + w0/Qz*s + w0^2)/(s^2 + w0/Qp*s + w0^2) */
                float Qz = Q / Af, Qp = Q * Af;
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = (w0f/Qz)*w1f, k1 = (w0f/Qp)*w1f;
                float n2 = (w0f/Qz)*w2f, k2 = (w0f/Qp)*w2f;
                H1sq = (double)((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                H2sq = (double)((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else {
                /* f32 H1sq with (d1*d1 + n1*n1)/(d1*d1 + k1*k1) where Qz=Q/Af, Qp=Q*Af, WITH sqrtf */
                float Qz = Q / Af, Qp = Q * Af;
                float d1 = w0f*w0f - w1f*w1f, d2 = w0f*w0f - w2f*w2f;
                float n1 = (w0f/Qz)*w1f, k1 = (w0f/Qp)*w1f;
                float n2 = (w0f/Qz)*w2f, k2 = (w0f/Qp)*w2f;
                float h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                float h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
                H1sq = (double)h1*(double)h1; H2sq = (double)h2*(double)h2;
            }

            double A1 = 1.0, A2 = 1.0;
            if (am == 0) {
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            } else if (am == 1) {
                float s0 = 1.0f + a1 + a2, s1 = 1.0f - a1 + a2;
                float A0 = s0*s0, A1v = s1*s1, A2v = -4.0f*a2;
                A1 = (double)(0.75f*A0 + 0.25f*A1v + 0.75f*A2v);
                A2 = (double)(0.25f*A0 + 0.75f*A1v + 0.75f*A2v);
            } else if (am == 2) {
                float base = 1.0f + a1*a1 + a2*a2 - a2;
                float cross = a1*(1.0f + a2);
                A1 = (double)(base + cross); A2 = (double)(base - cross);
            } else if (am == 3) {
                double a1d = a1, a2d = a2;
                A1 = 1+a1d*a1d+a2d*a2d + a1d*(1+a2d) - a2d;
                A2 = 1+a1d*a1d+a2d*a2d - a1d*(1+a2d) - a2d;
            } else if (am == 4) {
                float r1 = 1.0f + 0.5f*(a1 - a2), i1 = 0.8660254037844386f*(a1 + a2);
                float r2 = 1.0f - 0.5f*(a1 + a2), i2 = 0.8660254037844386f*(a1 - a2);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            } else if (am == 5) {
                /* f32 A1f * H1sqf */
                const float s32 = 0.8660254037844386f;
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                A1 = (double)((r1*r1 + i1*i1) * (float)H1sq) / H1sq;
                A2 = (double)((r2*r2 + i2*i2) * (float)H2sq) / H2sq;
            } else if (am == 6) {
                /* f32 Vicanek A1f * H1sqf */
                float s0 = 1.0f + a1 + a2, s1 = 1.0f - a1 + a2;
                float A0 = s0*s0, A1v = s1*s1, A2v = -4.0f*a2;
                float A1f = 0.75f*A0 + 0.25f*A1v + 0.75f*A2v;
                float A2f = 0.25f*A0 + 0.75f*A1v + 0.75f*A2v;
                A1 = (double)(A1f * (float)H1sq) / H1sq;
                A2 = (double)(A2f * (float)H2sq) / H2sq;
            } else {
                /* f32 poly * H1sqf */
                float base = 1.0f + a1*a1 + a2*a2 - a2;
                float cross = a1*(1.0f + a2);
                A1 = (double)((base + cross) * (float)H1sq) / H1sq;
                A2 = (double)((base - cross) * (float)H2sq) / H2sq;
            }

            double s0d = 1.0 + (double)a1 + (double)a2;
            double M0d = (sm == 2) ? (double)((1.0f + a1 + a2)*(1.0f + a1 + a2)) : (s0d * s0d);
            double M1d = A1 * H1sq;
            double M2d = A2 * H2sq;
            double B1d = M0d - 2.0*M1d + 2.0*M2d;
            double B2d = (sm == 1) ? ((6.0*M1d - 4.0*M0d - 2.0*M2d)/3.0)
                                   : (2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d);
            double sB1 = sqrt(B1d);
            double Wd = 0.5*(s0d + sB1);
            double b1d = 0.5*(s0d - sB1);
            double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d));
            double b2d = Wd - b0d;

            float b0 = (float)b0d, b1 = (float)b1d, b2 = (float)b2d;
            int u0 = ulpd(b0, PK20[i].b0), u1 = ulpd(b1, PK20[i].b1), u2 = ulpd(b2, PK20[i].b2);
            if (!u0) ex0++; if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
            err_m[i] = b0d - (double)PK20[i].b0 + err_ora[i];
        }
        /* Compute correlation between err_m and err_ora */
        double sx=0,sy=0,sxx=0,syy=0,sxy=0;
        for (int i=0;i<20;i++) { sx+=err_ora[i]; sy+=err_m[i]; }
        sx/=20; sy/=20;
        for (int i=0;i<20;i++) { double dx=err_ora[i]-sx, dy=err_m[i]-sy; sxx+=dx*dx; syy+=dy*dy; sxy+=dx*dy; }
        double corr = (sxx>0 && syy>0) ? sxy/sqrt(sxx*syy) : 0.0;
        R[nr++] = (Res){hm, am, sm, ex0, ex1, ex2, tot, maxu, corr};
    }
    qsort(R, nr, sizeof(Res), cmp_res);
    printf("=== TOP 20 [%s] ===\n", tag);
    for (int k = 0; k < 20; k++)
        printf("  #%2d: hm=%2d am=%d sm=%d -> ex=(%2d,%2d,%2d) tot=%4d max=%2d corr=%+.4f\n",
               k+1, R[k].hm, R[k].am, R[k].sm, R[k].ex0, R[k].ex1, R[k].ex2, R[k].tot, R[k].maxu, R[k].corr_b2);
    return 0;
}
