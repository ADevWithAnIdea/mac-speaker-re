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

int main(int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "";
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    const float LN10_20 = 0.11512925464970229f;
    const float LOG2_10_20 = 0.16609640474436812f;

    /* Test all combinations of:
       - G / A computation (gm = 0..7)
       - w0 computation (wm = 0..5)
       - sig & wd computation (sm = 0..5)
       - exp/exp2 (em = 0..3)
    */
    for (int gm = 0; gm < 8; gm++)
    for (int wm = 0; wm < 6; wm++)
    for (int sm = 0; sm < 6; sm++)
    for (int em = 0; em < 4; em++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float A = 1.0f;
            if (gm == 0) A = sqrtf(powf(10.0f, 0.05f * g));
            else if (gm == 1) A = powf(10.0f, g / 40.0f);
            else if (gm == 2) A = powf(10.0f, 0.025f * g);
            else if (gm == 3) A = expf(g * (LN10_20 * 0.5f));
            else if (gm == 4) A = exp2f(g * (LOG2_10_20 * 0.5f));
            else if (gm == 5) A = (float)pow(10.0, (double)g / 40.0);
            else if (gm == 6) A = sqrtf(powf(10.0f, g / 20.0f));
            else A = sqrtf(exp2f(g * LOG2_10_20));

            float Qp = Q * A;
            float w0 = 0;
            if (wm == 0) w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            else if (wm == 1) w0 = 2.0f * PIf * f0 / 48000.0f;
            else if (wm == 2) w0 = 2.0f * PIf * (f0 / 48000.0f);
            else if (wm == 3) w0 = (float)(2.0 * (double)PIf * (double)f0 / 48000.0);
            else if (wm == 4) w0 = f0 * (float)(2.0 * PId / 48000.0);
            else w0 = f0 * (2.0f * PIf / 48000.0f);

            float sig = 0, wd = 0;
            if (sm == 0) { sig = w0 / (2.0f * Qp); float sw = sig / w0; wd = w0 * sqrtf(1.0f - sw * sw); }
            else if (sm == 1) { sig = w0 / (2.0f * Qp); wd = sqrtf(w0 * w0 - sig * sig); }
            else if (sm == 2) { float q = 1.0f / (2.0f * Qp); sig = w0 * q; wd = w0 * sqrtf(1.0f - q * q); }
            else if (sm == 3) { sig = 0.5f * w0 / Qp; wd = sqrtf(w0 * w0 - sig * sig); }
            else if (sm == 4) { sig = w0 / (2.0f * Q * A); wd = w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)); }
            else { double w0d = 2.0 * PId * (double)f0 / 48000.0; double sigd = w0d / (2.0 * (double)Qp); sig = (float)sigd; wd = (float)sqrt(w0d*w0d - sigd*sigd); }

            float r = 0, a1 = 0, a2 = 0;
            if (em == 0) { r = exp2f(-sig * LOG2Ef); a1 = -2.0f * r * cosf(wd); a2 = exp2f(-2.0f * sig * LOG2Ef); }
            else if (em == 1) { r = expf(-sig); a1 = -2.0f * r * cosf(wd); a2 = expf(-2.0f * sig); }
            else if (em == 2) { r = expf(-sig); a1 = -2.0f * r * cosf(wd); a2 = r * r; }
            else { r = exp2f(-sig * LOG2Ef); a1 = -2.0f * r * cosf(wd); a2 = r * r; }

            int u1 = ulpd(a1, PK20[i].a1), u2 = ulpd(a2, PK20[i].a2);
            if (u1 == 0) ex1++;
            if (u2 == 0) ex2++;
            tot += abs(u1) + abs(u2);
        }
        if (ex1 + ex2 >= 38) {
            printf("[%s] gm=%d wm=%d sm=%d em=%d -> a1=%2d/20 a2=%2d/20 tot=%2d\n", tag, gm, wm, sm, em, ex1, ex2, tot);
        }
    }
    return 0;
}
