#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"
#include "clean12_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    const float s32 = 0.8660254037844386f;

    /* Test Fejer-Riesz (R0, R1, R2) in float32 AND mixed float32/double!
       Also test Vicanek's exact paper equations (with phi0, phi1, phi2)! */
    for (int mode = 0; mode < 6; mode++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;
            float Gf = powf(10.0f, 0.05f * g), Af = sqrtf(Gf);
            float w0f = (float)(2.0 * PId * (double)f0 / 48000.0);
            float w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
            float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
            float n1 = w0f*w1f*Af/Q, k1 = w0f*w1f/(Q*Af);
            float n2 = w0f*w2f*Af/Q, k2 = w0f*w2f/(Q*Af);
            float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
            float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));
            float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
            float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
            float A1f = r1*r1 + i1*i1, A2f = r2*r2 + i2*i2;

            float M0f, M1f, M2f;
            if (mode < 3) {
                float s0f = 1.0f + a1 + a2;
                M0f = s0f * s0f;
                M1f = A1f * (h1 * h1);
                M2f = A2f * (h2 * h2);
            } else {
                /* Exact double M0, M1, M2 cast to float32 */
                double a1d=a1, a2d=a2, Gd=pow(10.0, (double)g/20.0), Ad=sqrt(Gd);
                double u1=8000.0/(double)f0, u2=16000.0/(double)f0, dd1=1-u1*u1, dd2=1-u2*u2;
                double H1=(dd1*dd1+(u1*Ad/Q)*(u1*Ad/Q))/(dd1*dd1+(u1/(Q*Ad))*(u1/(Q*Ad)));
                double H2=(dd2*dd2+(u2*Ad/Q)*(u2*Ad/Q))/(dd2*dd2+(u2/(Q*Ad))*(u2/(Q*Ad)));
                double A1d=1+a1d*a1d+a2d*a2d+a1d*(1+a2d)-a2d, A2d=1+a1d*a1d+a2d*a2d-a1d*(1+a2d)-a2d;
                double s0d=1+a1d+a2d;
                M0f = (float)(s0d*s0d); M1f = (float)(A1d*H1); M2f = (float)(A2d*H2);
            }

            float b0=0, b1=0, b2=0;
            if (mode % 3 == 0) {
                /* Direct autocorrelation (R0, R1, R2) in float32 -> quadratic for (b0+b2), (b0-b2) */
                /* Wait: (b0+b2)^2 + b1^2 = R0 + 2*R2, 2*b1*(b0+b2) = 2*R1
                   => (b0+b2+b1)^2 = R0+2R2+2R1 = M0
                   => (b0+b2-b1)^2 = R0+2R2-2R1 = B1
                   => (b0-b2)^2 = R0 - 2*R2 - b1^2!  NO W^2 + B2 CANCELLATION?! CHECK! */
                float R0 = (M0f + 2.0f*M2f) / 3.0f;
                float R1 = 0.5f * (M1f - M2f);
                float R2 = (M0f - 1.5f*M1f + 0.5f*M2f) / 3.0f;
                float s0 = sqrtf(M0f);
                float B1 = R0 + 2.0f*R2 - 2.0f*R1;
                float sB1 = sqrtf(B1);
                float W = 0.5f * (s0 + sB1);
                b1 = 0.5f * (s0 - sB1);
                float diff2 = R0 - 2.0f*R2 - b1*b1;
                if (diff2 < 0) diff2 = 0;
                float D = sqrtf(diff2);
                b0 = 0.5f * (W + D);
                b2 = 0.5f * (W - D);
            } else if (mode % 3 == 1) {
                /* R0, R1, R2 in float32, spectral factorization via z-roots!
                   R2*y^2 + R1*y + (R0 - 2*R2) = 0, y = z + 1/z */
                double R0 = ((double)M0f + 2.0*(double)M2f) / 3.0;
                double R1 = 0.5 * ((double)M1f - (double)M2f);
                double R2 = ((double)M0f - 1.5*(double)M1f + 0.5*(double)M2f) / 3.0;
                double s0 = sqrt((double)M0f);
                double B1 = R0 + 2.0*R2 - 2.0*R1;
                double sB1 = sqrt(B1);
                double W = 0.5*(s0 + sB1), b1d = 0.5*(s0 - sB1);
                double D = sqrt(R0 - 2.0*R2 - b1d*b1d);
                b0 = (float)(0.5*(W + D)); b1 = (float)b1d; b2 = (float)(0.5*(W - D));
            } else {
                /* 3-point DFT in float32 -> W = (s0+sB1)/2, b0 = (W+sqrt(W^2-4*R2))/2, b2 = R2/b0 */
                float R2 = (M0f - 1.5f*M1f + 0.5f*M2f) / 3.0f;
                float B1 = M0f - 2.0f*M1f + 2.0f*M2f;
                float s0 = 1.0f + a1 + a2;
                float sB1 = sqrtf(B1);
                float W = 0.5f * (s0 + sB1);
                b1 = 0.5f * (s0 - sB1);
                float disc = W*W - 4.0f*R2;
                if (disc < 0) disc = 0;
                b0 = 0.5f * (W + sqrtf(disc));
                b2 = R2 / b0;
            }
            int u0 = ulpd(b0, PK20[i].b0), u1 = ulpd(b1, PK20[i].b1), u2 = ulpd(b2, PK20[i].b2);
            if (!u0) ex0++; if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
        }
        printf("mode=%d: ex=(%2d,%2d,%2d)/20 tot=%4d max=%3d\n", mode, ex0, ex1, ex2, tot, maxu);
    }
    return 0;
}
