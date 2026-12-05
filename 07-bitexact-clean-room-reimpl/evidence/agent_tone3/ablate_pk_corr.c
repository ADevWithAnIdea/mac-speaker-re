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

static void pcorr(const char *nm, double *x, double *y) {
    double sx=0,sy=0,sxx=0,syy=0,sxy=0,rmse=0;
    for (int i=0;i<20;i++) { sx+=x[i]; sy+=y[i]; rmse+=(x[i]-y[i])*(x[i]-y[i]); }
    sx/=20; sy/=20;
    for (int i=0;i<20;i++) { double dx=x[i]-sx, dy=y[i]-sy; sxx+=dx*dx; syy+=dy*dy; sxy+=dx*dy; }
    printf("  %-18s: corr=%+.4f  rmse=%.3e  (vs zero rmse=%.3e)\n", nm, sxy/sqrt(sxx*syy), sqrt(rmse/20), sqrt(sxx/20));
}
int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    /* Compute oracle M1_ora, M2_ora and exact double M1_ex, M2_ex! */
    printf("Slot | dM1_ora   | dM1(f32A) | dM1(f32H) | dM2_ora   | dM2(f32A) | dM2(f32H) | dB2_ora   | dB2(f32A) | dB2(f32H)\n");
    double o_b2[20], a_b2[20], h_b2[20], ah_b2[20], f_b2[20];
    double o_m1[20], a_m1[20], h_m1[20];
    double o_m2[20], a_m2[20], h_m2[20];

    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double b0 = PK20[i].b0, b1 = PK20[i].b1, b2 = PK20[i].b2;

        /* Oracle M0, M1, M2, B2 */
        double M0_o = (b0+b1+b2)*(b0+b1+b2);
        double M1_o = b0*b0+b1*b1+b2*b2 + b1*(b0+b2) - b0*b2;
        double M2_o = b0*b0+b1*b1+b2*b2 - b1*(b0+b2) - b0*b2;
        double B2_o = -4.0*b0*b2;

        /* Exact double A1, A2, H1, H2, M0, M1, M2, B2 */
        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1_ex = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2_ex = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1_ex = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2_ex = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0_ex = s0*s0;
        double M1_ex = A1_ex * H1_ex, M2_ex = A2_ex * H2_ex;
        double B2_ex = 2*M1_ex - (4.0/3.0)*M0_ex - (2.0/3.0)*M2_ex;

        /* f32 A1f, A2f (o=6) */
        float a1f = PK20[i].a1, a2f = PK20[i].a2;
        float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = s32*(a1f + a2f);
        float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = s32*(a1f - a2f);
        double A1_f = (double)(r1*r1 + i1*i1), A2_f = (double)(r2*r2 + i2*i2);

        /* f32 H1f, H2f (hm=0) */
        float Gf = powf(10.0f, 0.05f*(float)g), Af = sqrtf(Gf);
        float w0f = (float)(2.0 * PId * f0 / 48000.0);
        float w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float n1 = w0f*w1f*Af/(float)Q, k1 = w0f*w1f/((float)Q*Af);
        float n2 = w0f*w2f*Af/(float)Q, k2 = w0f*w2f/((float)Q*Af);
        float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));
        double H1_f = (double)h1*(double)h1, H2_f = (double)h2*(double)h2;

        double M1_a = A1_f * H1_ex, M2_a = A2_f * H2_ex;
        double M1_h = A1_ex * H1_f, M2_h = A2_ex * H2_f;
        double M1_ah = A1_f * H1_f, M2_ah = A2_f * H2_f;

        o_m1[i] = M1_o - M1_ex; a_m1[i] = M1_a - M1_ex; h_m1[i] = M1_h - M1_ex;
        o_m2[i] = M2_o - M2_ex; a_m2[i] = M2_a - M2_ex; h_m2[i] = M2_h - M2_ex;
        o_b2[i] = B2_o - B2_ex;
        a_b2[i] = (2*M1_a - (4.0/3.0)*M0_ex - (2.0/3.0)*M2_a) - B2_ex;
        h_b2[i] = (2*M1_h - (4.0/3.0)*M0_ex - (2.0/3.0)*M2_h) - B2_ex;
        ah_b2[i] = (2*M1_ah - (4.0/3.0)*M0_ex - (2.0/3.0)*M2_ah) - B2_ex;
        /* Also test pure f32 solver error with EXACT double M0,M1,M2! */
        float B2_f32 = 2.0f*(float)M1_ex - (4.0f/3.0f)*(float)M0_ex - (2.0f/3.0f)*(float)M2_ex;
        f_b2[i] = (double)B2_f32 - B2_ex;
        printf("S%02d  | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e | %+9.2e\n",
               PK20[i].slot, o_m1[i], a_m1[i], h_m1[i], o_m2[i], a_m2[i], h_m2[i], o_b2[i], a_b2[i], h_b2[i]);
        (void)M0_o;
    }

    double z[20]={0};
    printf("\nCorrelations with oracle (M1_o - M1_ex), (M2_o - M2_ex), (B2_o - B2_ex):\n");
    pcorr("M1: f32 A only", o_m1, a_m1);
    pcorr("M1: f32 H only", o_m1, h_m1);
    pcorr("M2: f32 A only", o_m2, a_m2);
    pcorr("M2: f32 H only", o_m2, h_m2);
    pcorr("B2: f32 A only", o_b2, a_b2);
    pcorr("B2: f32 H only", o_b2, h_b2);
    pcorr("B2: f32 A+H",    o_b2, ah_b2);
    pcorr("B2: f32 B2 only",o_b2, f_b2);
    (void)z;
    return 0;
}
