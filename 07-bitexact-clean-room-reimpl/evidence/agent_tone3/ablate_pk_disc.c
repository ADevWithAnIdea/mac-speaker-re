#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"

static void pcorr(const char *nm, double *x, double *y) {
    double sx=0,sy=0,sxx=0,syy=0,sxy=0,rmse=0;
    for (int i=0;i<20;i++) { sx+=x[i]; sy+=y[i]; rmse+=(x[i]-y[i])*(x[i]-y[i]); }
    sx/=20; sy/=20;
    for (int i=0;i<20;i++) { double dx=x[i]-sx, dy=y[i]-sy; sxx+=dx*dx; syy+=dy*dy; sxy+=dx*dy; }
    printf("  %-26s: corr=%+.4f  rmse=%.3e  (zero=%.3e)\n", nm, sxy/sqrt(sxx*syy), sqrt(rmse/20), sqrt(sxx/20));
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    double d_ora[20], d_A[20], d_H[20], d_AH[20], d_Hnosqrt[20], d_H_f0[20], d_H_w0p[20], d_A_vic[20], d_A_poly[20];
    printf("Slot | d_ora     | d(f32A)   | d(f32H)   | d(f32A+H) | d(Hnosq)  | d(H_f0)\n");
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double b0 = PK20[i].b0, b2 = PK20[i].b2;
        double disc_o = (b0 - b2) * (b0 - b2);

        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1_ex = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2_ex = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1_ex = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2_ex = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0;

        #define CALC_DISC(AA1, AA2, HH1, HH2) ({ \
            double _m1 = (AA1)*(HH1), _m2 = (AA2)*(HH2); \
            double _b1 = M0 - 2*_m1 + 2*_m2; \
            double _b2 = 2*_m1 - (4.0/3.0)*M0 - (2.0/3.0)*_m2; \
            double _w = 0.5*(s0 + sqrt(_b1)); \
            _w*_w + _b2; })

        double disc_ex = CALC_DISC(A1_ex, A2_ex, H1_ex, H2_ex);

        float a1f = PK20[i].a1, a2f = PK20[i].a2;
        float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = s32*(a1f + a2f);
        float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = s32*(a1f - a2f);
        double A1_f = (double)(r1*r1 + i1*i1), A2_f = (double)(r2*r2 + i2*i2);

        float s0f = 1.0f+a1f+a2f, s1f = 1.0f-a1f+a2f;
        double A1_v = (double)(0.75f*s0f*s0f + 0.25f*s1f*s1f - 3.0f*a2f);
        double A2_v = (double)(0.25f*s0f*s0f + 0.75f*s1f*s1f - 3.0f*a2f);

        float base = 1.0f + a1f*a1f + a2f*a2f - a2f, cross = a1f*(1.0f + a2f);
        double A1_p = (double)(base + cross), A2_p = (double)(base - cross);

        float Gf = powf(10.0f, 0.05f*(float)g), Af = sqrtf(Gf);
        float w0f = (float)(2.0 * PId * f0 / 48000.0);
        float w0p = 2.0f * PIf * (float)f0 / 48000.0f;
        float w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float n1 = w0f*w1f*Af/(float)Q, k1 = w0f*w1f/((float)Q*Af);
        float n2 = w0f*w2f*Af/(float)Q, k2 = w0f*w2f/((float)Q*Af);
        float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));
        double H1_f = (double)h1*(double)h1, H2_f = (double)h2*(double)h2;
        double H1_ns = (double)((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        double H2_ns = (double)((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));

        float f0f = (float)f0, f1f = 8000.0f, f2f = 16000.0f;
        float df1 = f0f*f0f - f1f*f1f, df2 = f0f*f0f - f2f*f2f;
        float nf1 = f0f*f1f*Af/(float)Q, kf1 = f0f*f1f/((float)Q*Af);
        float nf2 = f0f*f2f*Af/(float)Q, kf2 = f0f*f2f/((float)Q*Af);
        float hf1 = sqrtf((df1*df1 + nf1*nf1)/(df1*df1 + kf1*kf1));
        float hf2 = sqrtf((df2*df2 + nf2*nf2)/(df2*df2 + kf2*kf2));
        double H1_f0 = (double)hf1*(double)hf1, H2_f0 = (double)hf2*(double)hf2;

        float dp1 = w0p*w0p - w1f*w1f, dp2 = w0p*w0p - w2f*w2f;
        float np1 = w0p*w1f*Af/(float)Q, kp1 = w0p*w1f/((float)Q*Af);
        float np2 = w0p*w2f*Af/(float)Q, kp2 = w0p*w2f/((float)Q*Af);
        float hp1 = sqrtf((dp1*dp1 + np1*np1)/(dp1*dp1 + kp1*kp1));
        float hp2 = sqrtf((dp2*dp2 + np2*np2)/(dp2*dp2 + kp2*kp2));
        double H1_wp = (double)hp1*(double)hp1, H2_wp = (double)hp2*(double)hp2;

        d_ora[i]     = disc_o - disc_ex;
        d_A[i]       = CALC_DISC(A1_f, A2_f, H1_ex, H2_ex) - disc_ex;
        d_A_vic[i]   = CALC_DISC(A1_v, A2_v, H1_ex, H2_ex) - disc_ex;
        d_A_poly[i]  = CALC_DISC(A1_p, A2_p, H1_ex, H2_ex) - disc_ex;
        d_H[i]       = CALC_DISC(A1_ex, A2_ex, H1_f, H2_f) - disc_ex;
        d_AH[i]      = CALC_DISC(A1_f, A2_f, H1_f, H2_f) - disc_ex;
        d_Hnosqrt[i] = CALC_DISC(A1_ex, A2_ex, H1_ns, H2_ns) - disc_ex;
        d_H_f0[i]    = CALC_DISC(A1_ex, A2_ex, H1_f0, H2_f0) - disc_ex;
        d_H_w0p[i]   = CALC_DISC(A1_ex, A2_ex, H1_wp, H2_wp) - disc_ex;

        printf("S%02d  | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e\n",
               PK20[i].slot, d_ora[i], d_A[i], d_H[i], d_AH[i], d_Hnosqrt[i], d_H_f0[i]);
    }
    printf("\nCorrelations with d_ora = (b0_o - b2_o)^2 - disc_ex:\n");
    pcorr("f32 A (r^2+i^2) only", d_ora, d_A);
    pcorr("f32 A (Vicanek) only", d_ora, d_A_vic);
    pcorr("f32 A (poly) only",    d_ora, d_A_poly);
    pcorr("f32 H (w0 sqrtf) only",d_ora, d_H);
    pcorr("f32 H (w0 nosqrt) only",d_ora, d_Hnosqrt);
    pcorr("f32 H (f0 sqrtf) only",d_ora, d_H_f0);
    pcorr("f32 H (w0p sqrtf) only",d_ora, d_H_w0p);
    pcorr("f32 A + H (w0 sqrtf)", d_ora, d_AH);
    return 0;
}
