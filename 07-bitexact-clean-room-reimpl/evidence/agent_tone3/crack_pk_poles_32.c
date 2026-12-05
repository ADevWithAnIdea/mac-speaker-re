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
    const float LN10_20f = 0.11512925464970229f;
    const float LOG2_10_20f = 0.16609640474436812f;

    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    for (int gm = 0; gm < 8; gm++)
    for (int wm = 0; wm < 4; wm++)
    for (int cm = 0; cm < 4; cm++)
    for (int em = 0; em < 4; em++) {
        int ex1=0, ex2=0, tot=0;
        int ex1_20=0, ex2_20=0;
        for (int i = 0; i < 32; i++) {
            float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
            float A = 1.0f;
            if (gm == 0) A = sqrtf(powf(10.0f, 0.05f * g));
            else if (gm == 1) A = sqrtf(__exp10f(0.05f * g));
            else if (gm == 2) A = __exp10f(0.025f * g);
            else if (gm == 3) A = powf(10.0f, 0.025f * g);
            else if (gm == 4) A = sqrtf(exp2f(g * LOG2_10_20f));
            else if (gm == 5) A = exp2f(g * (0.5f * LOG2_10_20f));
            else if (gm == 6) A = sqrtf(expf(g * LN10_20f));
            else A = (float)sqrt(pow(10.0, 0.05 * (double)g));

            float Qp = Q * A;
            float w0;
            if (wm == 0) w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            else if (wm == 1) w0 = 2.0f * PIf * f0 / 48000.0f;
            else if (wm == 2) w0 = (float)(2.0 * (double)PIf * (double)f0 / 48000.0);
            else w0 = 2.0f * PIf * (f0 / 48000.0f);

            float sig = w0 / (2.0f * Qp);
            float sw = sig / w0;
            float wd = w0 * sqrtf(1.0f - sw * sw);
            float wd_fma = w0 * sqrtf(fmaf(-sw, sw, 1.0f));
            float wd_s = sqrtf(fmaf(w0, w0, -(sig * sig)));

            float cw;
            if (cm == 0) cw = cosf(wd);
            else if (cm == 1) cw = (float)cos((double)wd);
            else if (cm == 2) cw = (float)cos((double)wd_fma);
            else cw = (float)cos((double)wd_s);

            float r, a2;
            if (em == 0) { r = exp2f(-sig * LOG2Ef); a2 = exp2f(-2.0f * sig * LOG2Ef); }
            else if (em == 1) { r = expf(-sig); a2 = expf(-2.0f * sig); }
            else if (em == 2) { r = (float)exp(-(double)sig); a2 = (float)exp(-2.0*(double)sig); }
            else { r = exp2f(-sig * LOG2Ef); a2 = expf(-2.0f * sig); }

            float a1 = -2.0f * r * cw;
            int u1 = ulpd(a1, ALL[i].a1), u2 = ulpd(a2, ALL[i].a2);
            if (!u1) { ex1++; if (i < 20) ex1_20++; }
            if (!u2) { ex2++; if (i < 20) ex2_20++; }
            tot += abs(u1) + abs(u2);
        }
        if (ex1 + ex2 >= 55 || ex1_20 + ex2_20 >= 37) {
            printf("gm=%d wm=%d cm=%d em=%d -> ALL32=(%2d,%2d)=%2d/64 tot=%2d | PK20=(%2d,%2d)=%2d/40\n",
                   gm, wm, cm, em, ex1, ex2, ex1+ex2, tot, ex1_20, ex2_20, ex1_20+ex2_20);
        }
    }
    return 0;
}
