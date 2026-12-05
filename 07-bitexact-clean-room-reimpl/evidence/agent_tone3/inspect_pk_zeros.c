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

/* Invert exact oracle (b0,b1,b2,a1,a2) to implied M1_ora, M2_ora and H1sq_ora, H2sq_ora! */
int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    printf("Slot | f0       | Q     | g     | dH1/H1 (rel) | dH2/H2 (rel) | dM0/M0 (rel) | fma_ulps (b0,b1,b2)\n");
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double b0 = PK20[i].b0, b1 = PK20[i].b1, b2 = PK20[i].b2;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;

        /* Oracle |B(e^{jw})|^2 and |A(e^{jw})|^2 at w=0, pi/3, 2*pi/3 in exact double */
        double B0_o = (b0+b1+b2)*(b0+b1+b2);
        double A0_o = (1+a1+a2)*(1+a1+a2);
        double B1_o = b0*b0+b1*b1+b2*b2 + b1*(b0+b2) - b0*b2; /* cos(pi/3)=0.5, cos(2pi/3)=-0.5 */
        double B2_o = b0*b0+b1*b1+b2*b2 - b1*(b0+b2) - b0*b2;
        double A1_o = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2_o = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double H1sq_ora = B1_o / A1_o;
        double H2sq_ora = B2_o / A2_o;

        /* Exact analog |H_ana(w)|^2 at w1=pi/3 (8kHz), w2=2pi/3 (16kHz) */
        double G = pow(10.0, g / 20.0), A = sqrt(G);
        double u1 = 8000.0 / f0, u2 = 16000.0 / f0;
        double d1 = 1.0 - u1*u1, d2 = 1.0 - u2*u2;
        double H1sq_ex = (d1*d1 + (u1*A/Q)*(u1*A/Q)) / (d1*d1 + (u1/(Q*A))*(u1/(Q*A)));
        double H2sq_ex = (d2*d2 + (u2*A/Q)*(u2*A/Q)) / (d2*d2 + (u2/(Q*A))*(u2/(Q*A)));

        /* Also compute our FMA hm=0 am=0 sm=0 prediction */
        float Gf = powf(10.0f, 0.05f * (float)g), Af = sqrtf(Gf);
        float w0f = (float)(2.0 * PId * f0 / 48000.0);
        float w1f = PIf / 3.0f, w2f = 2.0f * PIf / 3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float n1 = w0f*w1f*Af/(float)Q, k1 = w0f*w1f/((float)Q*Af);
        float n2 = w0f*w2f*Af/(float)Q, k2 = w0f*w2f/((float)Q*Af);
        float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));
        const float s32 = 0.8660254037844386f;
        float a1f = PK20[i].a1, a2f = PK20[i].a2;
        float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = s32*(a1f + a2f);
        float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = s32*(a1f - a2f);
        float A1f = r1*r1 + i1*i1, A2f = r2*r2 + i2*i2;
        double s0d = 1.0 + a1 + a2, M0d = s0d*s0d;
        double M1d = (double)A1f * ((double)h1*(double)h1);
        double M2d = (double)A2f * ((double)h2*(double)h2);
        double B1d = M0d - 2.0*M1d + 2.0*M2d;
        double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
        double sB1 = sqrt(B1d), Wd = 0.5*(s0d + sB1), b1d = 0.5*(s0d - sB1);
        double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d)), b2d = Wd - b0d;

        printf("S%02d  | %8.2f | %5.3f | %5.3f | %+11.3e  | %+11.3e  | %+11.3e  | (%+3d,%+3d,%+3d)\n",
               PK20[i].slot, f0, Q, g,
               (H1sq_ora - H1sq_ex)/H1sq_ex,
               (H2sq_ora - H2sq_ex)/H2sq_ex,
               (B0_o - A0_o)/A0_o,
               ulpd((float)b0d, PK20[i].b0), ulpd((float)b1d, PK20[i].b1), ulpd((float)b2d, PK20[i].b2));
    }
    return 0;
}
