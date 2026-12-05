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

    /* Combine PK20 (20 cases) + CL12[0..11] (12 cases) = 32 peaking cases!
       Inspect the exact pole misses across all 32 cases! */
    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    /* Print detailed pole analysis for the misses: S09, S11, S25, C02, C04, C07, C09, C10! */
    printf("=== Detailed pole check on C07 (f0=6000, Q=1, A=2 EXACT!) and C04 (16000, Q=2, A=2 EXACT!) ===\n");
    int watch[6] = {4, 5, 15, 22, 24, 27}; /* S09, S11, S25, C02, C04, C07 */
    for (int wi = 0; wi < 6; wi++) {
        int i = watch[wi];
        float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
        float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
        float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
        float sig = w0 / (2.0f * Qp);
        float sw = sig / w0;
        float wd1 = w0 * sqrtf(1.0f - sw * sw);
        float wd2 = sqrtf(w0 * w0 - sig * sig);
        float wd3 = w0 * sqrtf(fmaf(-sw, sw, 1.0f));
        float wd4 = sqrtf(fmaf(w0, w0, -(sig * sig)));
        float r1 = exp2f(-sig * LOG2Ef), r2 = expf(-sig), r3 = (float)exp(-(double)sig);
        printf("id=%3d (f=%8.2f Q=%4.2f g=%6.3f) ref=(%.9g, %.9g):\n", ALL[i].slot, f0, Q, g, ALL[i].a1, ALL[i].a2);
        printf("  a1: exp2f+wd1=%+d, exp2f+wd2=%+d, exp2f+wd3=%+d, exp2f+wd4=%+d, expf+wd1=%+d, expd+wd1=%+d\n",
               ulpd(-2.0f*r1*cosf(wd1), ALL[i].a1), ulpd(-2.0f*r1*cosf(wd2), ALL[i].a1),
               ulpd(-2.0f*r1*cosf(wd3), ALL[i].a1), ulpd(-2.0f*r1*cosf(wd4), ALL[i].a1),
               ulpd(-2.0f*r2*cosf(wd1), ALL[i].a1), ulpd(-2.0f*r3*cosf(wd1), ALL[i].a1));
        printf("  a1 (cos double): exp2f+cosd(wd1)=%+d, expf+cosd(wd1)=%+d\n",
               ulpd((float)(-2.0*(double)r1*cos((double)wd1)), ALL[i].a1),
               ulpd((float)(-2.0*(double)r2*cos((double)wd1)), ALL[i].a1));
        printf("  a2: exp2f(-2sig)=%+d, expf(-2sig)=%+d, r1*r1=%+d, r2*r2=%+d, expd(-2sig)=%+d\n",
               ulpd(exp2f(-2.0f*sig*LOG2Ef), ALL[i].a2), ulpd(expf(-2.0f*sig), ALL[i].a2),
               ulpd(r1*r1, ALL[i].a2), ulpd(r2*r2, ALL[i].a2), ulpd((float)exp(-2.0*(double)sig), ALL[i].a2));
    }

    /* WAIT A SECOND!! Test ALL combinations of (w0, sig, wd, exp, cos, A) across ALL 32 cases!
       Including:
       - double w0, double sig, double wd -> float a1, a2? No, C05/C06 proved w0 or cos is float32!
       - WHAT ABOUT: float w0 = 2*PIf*f0/48000, double exp(-sig)*cos(wd)?
       - WHAT ABOUT: cosf(wd) vs __cosf vs Apple's vForce vvcosf / libm cosf?
       - WHAT ABOUT: double A = pow(10.0, g/40.0), float sig = (float)(w0d / (2*Q*A)), float wd = (float)sqrt(w0d^2 - sigd^2)?
       CHECK ALL OF THESE ON ALL 32 CASES! */
    printf("\n--- Testing mixed f64/f32 pole formulas across ALL 32 cases (showing >= 60/64) ---\n");
    for (int m = 0; m < 16; m++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        for (int i = 0; i < 32; i++) {
            float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
            double Gd = pow(10.0, (double)g / 20.0), Ad = sqrt(Gd);
            float Gf = powf(10.0f, g / 20.0f), Af = sqrtf(Gf);
            float a1 = 0, a2 = 0;
            if (m == 0) {
                /* current */
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sig = w0/(2.0f*Q*Af), sw = sig/w0;
                a1 = -2.0f*exp2f(-sig*LOG2Ef)*cosf(w0*sqrtf(1.0f-sw*sw));
                a2 = exp2f(-2.0f*sig*LOG2Ef);
            } else if (m == 1) {
                /* f32 w0 = 2*PIf*f0/fs, f64 exp/cos of f32 sig, wd */
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0/(2.0f*Q*Af), sw = sig/w0;
                float wd = w0*sqrtf(1.0f-sw*sw);
                a1 = (float)(-2.0*exp(-(double)sig)*cos((double)wd));
                a2 = (float)exp(-2.0*(double)sig);
            } else if (m == 2) {
                /* f32 w0 = (float)(2*PId*f0/fs), f64 exp/cos of f32 sig, wd */
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sig = w0/(2.0f*Q*Af), sw = sig/w0;
                float wd = w0*sqrtf(1.0f-sw*sw);
                a1 = (float)(-2.0*exp(-(double)sig)*cos((double)wd));
                a2 = (float)exp(-2.0*(double)sig);
            } else if (m == 3) {
                /* f64 w0 = 2*(double)PIf*f0/fs (PIf in double!!), f64 everything! */
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                double sig = w0/(2.0*(double)Q*Ad);
                double wd = sqrt(w0*w0 - sig*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(wd));
                a2 = (float)exp(-2.0*sig);
            } else if (m == 4) {
                /* f64 w0 = (double)(2*PIf*f0/48000.0f), f64 everything! */
                double w0 = (double)(2.0f*PIf*f0/48000.0f);
                double sig = w0/(2.0*(double)Q*Ad);
                double wd = sqrt(w0*w0 - sig*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(wd));
                a2 = (float)exp(-2.0*sig);
            } else if (m == 5) {
                /* f64 w0 = (double)(float)(2*PId*f0/48000.0), f64 everything! */
                double w0 = (double)(float)(2.0*PId*(double)f0/48000.0);
                double sig = w0/(2.0*(double)Q*Ad);
                double wd = sqrt(w0*w0 - sig*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(wd));
                a2 = (float)exp(-2.0*sig);
            } else if (m == 6) {
                /* f64 w0 = (double)(2*PIf*f0/48000.0f), f64 exp/cos, f32 Qp = Q*Af! */
                double w0 = (double)(2.0f*PIf*f0/48000.0f);
                double sig = w0/(2.0*(double)(Q*Af));
                double wd = sqrt(w0*w0 - sig*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(wd));
                a2 = (float)exp(-2.0*sig);
            } else if (m == 7) {
                /* f32 everything with expf and sqrtf(w0^2 - sig^2) */
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0/(2.0f*Q*Af);
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = -2.0f*expf(-sig)*cosf(wd);
                a2 = expf(-2.0f*sig);
            } else if (m == 8) {
                /* f32 everything with expf and r*r */
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0/(2.0f*Q*Af);
                float wd = sqrtf(w0*w0 - sig*sig);
                float r = expf(-sig);
                a1 = -2.0f*r*cosf(wd);
                a2 = r*r;
            } else if (m == 9) {
                /* f64 w0 = 2*(double)PIf*f0/fs, f32 sig, f64 cos/exp */
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                float sig = (float)(w0/(2.0*(double)Q*Ad));
                double wd = sqrt(w0*w0 - (double)sig*(double)sig);
                a1 = (float)(-2.0*exp(-(double)sig)*cos(wd));
                a2 = (float)exp(-2.0*(double)sig);
            } else if (m == 10) {
                /* f32 w0 = 2*PIf*f0/fs, f32 exp2f, f64 cos(wd) */
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0/(2.0f*Q*Af);
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = -2.0f*exp2f(-sig*LOG2Ef)*(float)cos((double)wd);
                a2 = exp2f(-2.0f*sig*LOG2Ef);
            } else if (m == 11) {
                /* f32 w0 = 2*PIf*f0/fs, f32 Qp = Q * powf(10, g/40), f32 expf, cosf */
                float Qp = Q * powf(10.0f, g/40.0f);
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0/(2.0f*Qp);
                float wd = w0*sqrtf(1.0f - 1.0f/(4.0f*Qp*Qp));
                a1 = -2.0f*expf(-sig)*cosf(wd);
                a2 = expf(-2.0f*sig);
            } else if (m == 12) {
                /* Vicanek exact: q = 1/(2*Qp), a1 = -2*exp(-q*w0)*cos(sqrt(1-q^2)*w0) in f64 with (double)PIf! */
                double Qp = (double)Q * Ad;
                double q = 1.0 / (2.0 * Qp);
                double w0 = 2.0 * (double)PIf * (double)f0 / 48000.0;
                a1 = (float)(-2.0 * exp(-q*w0) * cos(sqrt(1.0 - q*q)*w0));
                a2 = (float)exp(-2.0 * q * w0);
            } else if (m == 13) {
                /* Same as 12 with f32 q, f32 w0 = 2*PIf*f0/fs, f64 exp/cos! */
                float Qp = Q * Af;
                float q = 1.0f / (2.0f * Qp);
                float w0 = 2.0f * PIf * f0 / 48000.0f;
                a1 = (float)(-2.0 * exp(-(double)(q*w0)) * cos(sqrt(1.0 - (double)q*(double)q)*(double)w0));
                a2 = (float)exp(-2.0 * (double)(q * w0));
            } else if (m == 14) {
                /* f64 w0 = 2*PId*f0/fs, f32 cast at sig & wd! */
                double w0 = 2.0*PId*(double)f0/48000.0;
                double sig = w0/(2.0*(double)Q*Ad);
                float r = (float)exp(-sig);
                float c = (float)cos(sqrt(w0*w0 - sig*sig));
                a1 = -2.0f * r * c;
                a2 = r * r;
            } else {
                /* f64 w0 = 2*(double)PIf*f0/fs, f32 cast at r & c! */
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                double sig = w0/(2.0*(double)Q*Ad);
                float r = (float)exp(-sig);
                float c = (float)cos(sqrt(w0*w0 - sig*sig));
                a1 = -2.0f * r * c;
                a2 = r * r;
            }
            int u1 = ulpd(a1, ALL[i].a1), u2 = ulpd(a2, ALL[i].a2);
            if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u1) + abs(u2);
        }
        printf("m=%2d: a1=%2d/32 a2=%2d/32 (sum=%2d/64) tot=%3d\n", m, ex1, ex2, ex1+ex2, tot);
    }
    return 0;
}
