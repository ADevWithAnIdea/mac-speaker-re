#include <Accelerate/Accelerate.h>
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
    PkCase ALL[32];
    for (int i = 0; i < 20; i++) ALL[i] = PK20[i];
    for (int i = 0; i < 12; i++) { ALL[20+i] = CL12[i]; ALL[20+i].slot = 100 + i; }

    /* Test vForce vvexpf / vvcosf / vvpowf / powf(e, x) / w0 formulas! */
    float sigs[32], sigs2[32], wds[32], ex1_vv[32], ex2_vv[32], cos_vv[32];
    for (int wm = 0; wm < 6; wm++) {
        for (int i = 0; i < 32; i++) {
            float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
            float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
            float w0;
            if (wm == 0) w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            else if (wm == 1) w0 = (f0 / 24000.0f) * PIf;
            else if (wm == 2) w0 = 2.0f * PIf * f0 / 48000.0f;
            else if (wm == 3) w0 = (float)((double)f0 / 24000.0 * PId);
            else if (wm == 4) w0 = (float)(2.0 * (double)PIf * (double)f0 / 48000.0);
            else w0 = f0 * (PIf / 24000.0f);
            float sig = w0 / (2.0f * Qp), sw = sig / w0;
            sigs[i] = -sig;
            sigs2[i] = -2.0f * sig;
            wds[i] = w0 * sqrtf(1.0f - sw * sw);
        }
        int n = 32;
        vvexpf(ex1_vv, sigs, &n);
        vvexpf(ex2_vv, sigs2, &n);
        vvcosf(cos_vv, wds, &n);

        int e1_vv=0, e2_vv=0, e1_p=0, e2_p=0, e1_m0=0, e2_m0=0;
        for (int i = 0; i < 32; i++) {
            float a1_vv = -2.0f * ex1_vv[i] * cos_vv[i];
            float a2_vv = ex2_vv[i];
            if (!ulpd(a1_vv, ALL[i].a1)) e1_vv++;
            if (!ulpd(a2_vv, ALL[i].a2)) e2_vv++;

            float r_p = powf(2.718281828459045f, sigs[i]);
            float a1_p = -2.0f * r_p * cosf(wds[i]);
            float a2_p = powf(2.718281828459045f, sigs2[i]);
            if (!ulpd(a1_p, ALL[i].a1)) e1_p++;
            if (!ulpd(a2_p, ALL[i].a2)) e2_p++;

            float r0 = exp2f(sigs[i] * LOG2Ef);
            float a1_0 = (float)(-2.0 * (double)r0 * cos((double)wds[i]));
            float a2_0 = exp2f(sigs2[i] * LOG2Ef);
            if (!ulpd(a1_0, ALL[i].a1)) e1_m0++;
            if (!ulpd(a2_0, ALL[i].a2)) e2_m0++;
        }
        printf("wm=%d: vvexp+vvcos=(%2d,%2d)=%2d/64 | powf(e)=(%2d,%2d)=%2d/64 | exp2f+cosd=(%2d,%2d)=%2d/64\n",
               wm, e1_vv, e2_vv, e1_vv+e2_vv, e1_p, e2_p, e1_p+e2_p, e1_m0, e2_m0, e1_m0+e2_m0);
    }

    /* Print the 7 misses of wm=0 exp2f+cosd! */
    printf("\n7 misses of wm=0 exp2f+cosd:\n");
    for (int i = 0; i < 32; i++) {
        float f0 = ALL[i].f0, Q = ALL[i].Q, g = ALL[i].g;
        float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
        float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
        float sig = w0 / (2.0f * Qp), sw = sig / w0;
        float wd = w0 * sqrtf(1.0f - sw * sw);
        float r0 = exp2f(-sig * LOG2Ef);
        float a1_0 = (float)(-2.0 * (double)r0 * cos((double)wd));
        float a2_0 = exp2f(-2.0f * sig * LOG2Ef);
        int u1 = ulpd(a1_0, ALL[i].a1), u2 = ulpd(a2_0, ALL[i].a2);
        if (u1 || u2)
            printf("  id=%3d (f=%8.2f Q=%5.3f g=%6.3f): a1_ulp=%+d a2_ulp=%+d | w0=%.9g sig=%.9g wd=%.9g\n",
                   ALL[i].slot, f0, Q, g, u1, u2, w0, sig, wd);
    }
    return 0;
}
