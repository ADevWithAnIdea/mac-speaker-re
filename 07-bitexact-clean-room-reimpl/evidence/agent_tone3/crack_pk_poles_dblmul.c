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
    const float LOG2Ef = 1.4426950408889634f;
    const double LOG2Ed = 1.44269504088896340736;
    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    for (int m = 0; m < 10; m++) {
        int ex1=0, ex2=0, ex1_20=0, ex2_20=0, tot=0;
        const char *nm = "";
        int misses[32], nmiss = 0;
        for (int i = 0; i < 32; i++) {
            float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
            float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
            float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            float sig = w0 / (2.0f * Qp), sw = sig / w0;
            float wd = w0 * sqrtf(1.0f - sw * sw);
            float a1=0, a2=0;

            if (m == 0) {
                nm = "f32 r=exp2f, f64 -2*r*cos(wd)";
                float r = exp2f(-sig * LOG2Ef);
                a1 = (float)(-2.0 * (double)r * cos((double)wd));
                a2 = exp2f(-2.0f * sig * LOG2Ef);
            } else if (m == 1) {
                nm = "f64 exp(-sig) * cos(wd) from f32 sig, wd";
                a1 = (float)(-2.0 * exp(-(double)sig) * cos((double)wd));
                a2 = (float)exp(-2.0 * (double)sig);
            } else if (m == 2) {
                nm = "f64 exp2(-sig*LOG2Ed) * cos(wd) from f32 sig, wd";
                a1 = (float)(-2.0 * exp2(-(double)sig * LOG2Ed) * cos((double)wd));
                a2 = (float)exp2(-2.0 * (double)sig * LOG2Ed);
            } else if (m == 3) {
                nm = "f64 exp2(-sig*LOG2Ef) * cos(wd) from f32 sig, wd";
                a1 = (float)(-2.0 * exp2(-(double)(sig * LOG2Ef)) * cos((double)wd));
                a2 = (float)exp2(-(double)(2.0f * sig * LOG2Ef));
            } else if (m == 4) {
                nm = "f64 exp(-sig) * cos(w0*sqrt(1-sw^2)) [double sqrt]";
                a1 = (float)(-2.0 * exp(-(double)sig) * cos((double)w0 * sqrt(1.0 - (double)sw*(double)sw)));
                a2 = (float)exp(-2.0 * (double)sig);
            } else if (m == 5) {
                nm = "f64 -2*exp(-sig)*cos(sqrt(w0^2-sig^2)) from f32 w0, sig";
                a1 = (float)(-2.0 * exp(-(double)sig) * cos(sqrt((double)w0*(double)w0 - (double)sig*(double)sig)));
                a2 = (float)exp(-2.0 * (double)sig);
            } else if (m == 6) {
                nm = "f64 w0=2*PId*f0/48000, f32 sig=(float)(w0/(2*Qp)), f64 exp/cos(f32 wd)";
                double w0d = 2.0 * PId * (double)f0 / 48000.0;
                float sig2 = (float)(w0d / (2.0 * (double)Qp));
                float wd2 = (float)sqrt(w0d*w0d - (double)sig2*(double)sig2);
                a1 = (float)(-2.0 * exp(-(double)sig2) * cos((double)wd2));
                a2 = (float)exp(-2.0 * (double)sig2);
            } else if (m == 7) {
                nm = "f32 w0, f32 Qp, f64 sig=w0/(2*Qp), f64 wd=sqrt(w0^2-sig^2), f64 exp/cos";
                double w0d = (double)w0;
                double sigd = w0d / (2.0 * (double)Qp);
                double wdd = sqrt(w0d*w0d - sigd*sigd);
                a1 = (float)(-2.0 * exp(-sigd) * cos(wdd));
                a2 = (float)exp(-2.0 * sigd);
            } else if (m == 8) {
                nm = "f64 w0=2*PId*f0/48000, f32 A=sqrtf(powf(10,0.05*g)), f64 everything else";
                double w0d = 2.0 * PId * (double)f0 / 48000.0;
                double sigd = w0d / (2.0 * (double)Q * (double)A);
                double wdd = sqrt(w0d*w0d - sigd*sigd);
                a1 = (float)(-2.0 * exp(-sigd) * cos(wdd));
                a2 = (float)exp(-2.0 * sigd);
            } else {
                nm = "f32 r=expf(-sig), f64 -2*r*cos(wd)";
                float r = expf(-sig);
                a1 = (float)(-2.0 * (double)r * cos((double)wd));
                a2 = expf(-2.0f * sig);
            }
            int u1 = ulpd(a1, ALL[i].a1), u2 = ulpd(a2, ALL[i].a2);
            if (!u1) { ex1++; if (i<20) ex1_20++; }
            if (!u2) { ex2++; if (i<20) ex2_20++; }
            tot += abs(u1) + abs(u2);
            if (u1 || u2) misses[nmiss++] = ALL[i].slot * 10 + (u1?1:0) + (u2?2:0);
        }
        printf("m=%d: ALL32=(%2d,%2d)=%2d/64 tot=%3d | PK20=(%2d,%2d)=%2d/40 | %s\n",
               m, ex1, ex2, ex1+ex2, tot, ex1_20, ex2_20, ex1_20+ex2_20, nm);
        if (ex1 + ex2 >= 58) {
            printf("   misses:"); for (int k=0;k<nmiss;k++) printf(" %d", misses[k]); printf("\n");
        }
    }
    return 0;
}
