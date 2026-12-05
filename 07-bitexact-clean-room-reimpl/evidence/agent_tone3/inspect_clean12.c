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
    const float LOG2Ef = 1.4426950408889634f;

    printf("=== CLEAN 12: POLES & ZEROS (exact f64 vs current f32) ===\n");
    for (int i = 0; i < N_CL; i++) {
        float f0 = CL12[i].f0, Q = CL12[i].Q, g = CL12[i].g;
        float Gf = powf(10.0f, 0.05f * g), Af = sqrtf(Gf), Qp = Q * Af;
        float w0_d = (float)(2.0 * PId * (double)f0 / 48000.0);
        float w0_f = 2.0f * PIf * f0 / 48000.0f;
        float sig = w0_d / (2.0f * Qp), sw = sig / w0_d;
        float a1_d = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0_d * sqrtf(1.0f - sw * sw));
        float a2_d = exp2f(-2.0f * sig * LOG2Ef);

        float sig_f = w0_f / (2.0f * Qp), sw_f = sig_f / w0_f;
        float a1_f = -2.0f * exp2f(-sig_f * LOG2Ef) * cosf(w0_f * sqrtf(1.0f - sw_f * sw_f));
        float a2_f = exp2f(-2.0f * sig_f * LOG2Ef);

        /* Exact double zeros GIVEN oracle a1, a2 */
        double a1 = CL12[i].a1, a2 = CL12[i].a2;
        double Gd = pow(10.0, (double)g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/(double)f0, u2 = 16000.0/(double)f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1 = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2 = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1 = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2 = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0, M1 = A1*H1, M2 = A2*H2;
        double B1 = M0 - 2*M1 + 2*M2, B2 = 2*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double W = 0.5*(s0 + sqrt(B1)), b1d = 0.5*(s0 - sqrt(B1));
        double b0d = 0.5*(W + sqrt(W*W + B2)), b2d = W - b0d;

        /* Also exact double poles! */
        double w0dd = 2.0*PId*(double)f0/48000.0, sigdd = w0dd/(2.0*Q*Ad);
        float a1_dd = (float)(-2.0*exp(-sigdd)*cos(sqrt(w0dd*w0dd - sigdd*sigdd)));
        float a2_dd = (float)(exp(-2.0*sigdd));

        printf("C%02d (f=%5.0f Q=%3.1f g=%5.2f): poles_w0d=(%+3d,%+2d) poles_w0f=(%+3d,%+2d) poles_f64=(%+3d,%+2d) | zeros_f64=(%+3d,%+3d,%+3d)\n",
               i, f0, Q, g,
               ulpd(a1_d, CL12[i].a1), ulpd(a2_d, CL12[i].a2),
               ulpd(a1_f, CL12[i].a1), ulpd(a2_f, CL12[i].a2),
               ulpd(a1_dd, CL12[i].a1), ulpd(a2_dd, CL12[i].a2),
               ulpd((float)b0d, CL12[i].b0), ulpd((float)b1d, CL12[i].b1), ulpd((float)b2d, CL12[i].b2));
    }
    return 0;
}
