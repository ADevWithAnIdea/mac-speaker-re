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
    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    /* Print A(6.0f) for 15 formulas first! */
    float g6 = 6.0f;
    float a_ref = sqrtf(powf(10.0f, 0.05f * g6));
    printf("A(6.0) ref (sqrtf(powf(10,0.05*g))) = %.9g (0x%08x)\n", a_ref, *(uint32_t*)&a_ref);

    for (int am = 0; am < 16; am++) {
        int ex1=0, ex2=0, ex1_20=0, ex2_20=0, tot=0;
        const char *nm = "";
        float a6 = 0;
        for (int i = 0; i < 32; i++) {
            float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
            float A = 1.0f;
            if (am == 0) { nm = "sqrtf(powf(10, 0.05*g))"; A = sqrtf(powf(10.0f, 0.05f * g)); }
            else if (am == 1) { nm = "sqrtf(powf(10, g/20))"; A = sqrtf(powf(10.0f, g / 20.0f)); }
            else if (am == 2) { nm = "powf(10, g/40)"; A = powf(10.0f, g / 40.0f); }
            else if (am == 3) { nm = "powf(10, 0.025*g)"; A = powf(10.0f, 0.025f * g); }
            else if (am == 4) { nm = "expf(g * (ln10/40))"; A = expf(g * 0.05756462732485114f); }
            else if (am == 5) { nm = "sqrtf(expf(g * (ln10/20)))"; A = sqrtf(expf(g * 0.11512925464970229f)); }
            else if (am == 6) { nm = "exp2f(g * (log2(10)/40))"; A = exp2f(g * 0.08304820237218406f); }
            else if (am == 7) { nm = "sqrtf(exp2f(g * (log2(10)/20)))"; A = sqrtf(exp2f(g * 0.16609640474436812f)); }
            else if (am == 8) { nm = "exp2f(g/40 * log2(10))"; A = exp2f((g / 40.0f) * 3.321928094887362f); }
            else if (am == 9) { nm = "sqrtf(exp2f(g/20 * log2(10)))"; A = sqrtf(exp2f((g / 20.0f) * 3.321928094887362f)); }
            else if (am == 10) { nm = "exp2f(0.025*g * log2(10))"; A = exp2f((0.025f * g) * 3.321928094887362f); }
            else if (am == 11) { nm = "sqrtf(exp2f(0.05*g * log2(10)))"; A = sqrtf(exp2f((0.05f * g) * 3.321928094887362f)); }
            else if (am == 12) { nm = "expf(g/40 * ln10)"; A = expf((g / 40.0f) * 2.302585092994046f); }
            else if (am == 13) { nm = "sqrtf(expf(g/20 * ln10))"; A = sqrtf(expf((g / 20.0f) * 2.302585092994046f)); }
            else if (am == 14) { nm = "powf(10, 0.05*g * 0.5)"; A = powf(10.0f, (0.05f * g) * 0.5f); }
            else { nm = "exp2f((g*0.05f)*log2(10)*0.5f)"; A = exp2f(((g * 0.05f) * 3.321928094887362f) * 0.5f); }
            if (i == 22) a6 = A;

            float Qp = Q * A;
            float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            float sig = w0 / (2.0f * Qp), sw = sig / w0;
            float wd = w0 * sqrtf(1.0f - sw * sw);
            float r0 = exp2f(-sig * LOG2Ef);
            float a1 = (float)(-2.0 * (double)r0 * cos((double)wd));
            float a2 = exp2f(-2.0f * sig * LOG2Ef);

            int u1 = ulpd(a1, ALL[i].a1), u2 = ulpd(a2, ALL[i].a2);
            if (!u1) { ex1++; if (i<20) ex1_20++; }
            if (!u2) { ex2++; if (i<20) ex2_20++; }
            tot += abs(u1) + abs(u2);
        }
        printf("am=%2d (A6_ulp=%+d): ALL32=(%2d,%2d)=%2d/64 tot=%2d | PK20=(%2d,%2d)=%2d/40 | %s\n",
               am, ulpd(a6, a_ref), ex1, ex2, ex1+ex2, tot, ex1_20, ex2_20, ex1_20+ex2_20, nm);
    }
    return 0;
}
