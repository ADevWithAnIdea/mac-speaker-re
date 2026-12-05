#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "pk20_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;

    /* Test ALL subtle variations of Vicanek/impulse-invariant poles on PK20:
       Notice in Vicanek (2016) "Matched One-Pole Digital Shelving Filters" / "Matched Second Order Digital Filters":
         q = 1 / (2*Q_p)
         a1 = -2 * exp(-q*w0) * cos(sqrt(1 - q^2) * w0)
         a2 = exp(-2*q*w0)
       WAIT A SECOND!
       Look at the order of operations in Vicanek's paper:
         1. q = 1 / (2*Q_p)  OR  sig = w0 / (2*Q_p)
         2. sqrt(1 - q^2) * w0  (vs w0 * sqrt(1 - sw^2) vs sqrt(w0^2 - sig^2))
         3. exp(-q*w0) * (-2) * cos(...)  vs  (-2 * cos(...)) * exp(-q*w0)  vs  -2 * (exp * cos) !!
         4. Q_p = Q * sqrt(G) vs Q * pow(10, g/40) vs Q * exp2(g * ...)
         5. What about w0 = f0 * (2*PI/fs) vs 2*PI*f0/fs vs 2*PI*(f0/fs)?
         6. What about cosf vs __cosf vs cos?
    */
    int best = 0;
    for (int gm = 0; gm < 5; gm++)
    for (int wm = 0; wm < 6; wm++)
    for (int qm = 0; qm < 6; qm++)
    for (int om = 0; om < 4; om++)
    for (int em = 0; em < 3; em++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float A;
            if (gm == 0) A = sqrtf(powf(10.0f, 0.05f * g));
            else if (gm == 1) A = powf(10.0f, 0.025f * g);
            else if (gm == 2) A = powf(10.0f, g / 40.0f);
            else if (gm == 3) A = sqrtf(exp2f(g * 0.16609640474436812f));
            else A = exp2f(g * 0.08304820237218406f);
            float Qp = Q * A;
            float w0;
            if (wm == 0) w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            else if (wm == 1) w0 = 2.0f * PIf * f0 / 48000.0f;
            else if (wm == 2) w0 = 2.0f * PIf * (f0 / 48000.0f);
            else if (wm == 3) w0 = f0 * (float)(2.0 * PId / 48000.0);
            else if (wm == 4) w0 = f0 * (2.0f * PIf / 48000.0f);
            else w0 = (float)(2.0 * (double)PIf * (double)f0 / 48000.0);

            float sig = 0, wd = 0;
            if (qm == 0) {
                float q = 1.0f / (2.0f * Qp);
                sig = q * w0;
                wd = w0 * sqrtf(fmaf(-q, q, 1.0f));
            } else if (qm == 1) {
                float q = 1.0f / (2.0f * Qp);
                sig = q * w0;
                wd = w0 * sqrtf(1.0f - q * q);
            } else if (qm == 2) {
                float q = 0.5f / Qp;
                sig = w0 / (2.0f * Qp);
                wd = w0 * sqrtf(1.0f - q * q);
            } else if (qm == 3) {
                sig = w0 / (2.0f * Qp);
                float sw = sig / w0;
                wd = w0 * sqrtf(1.0f - sw * sw);
            } else if (qm == 4) {
                sig = w0 / (2.0f * Qp);
                wd = sqrtf(w0 * w0 - sig * sig);
            } else {
                sig = w0 / (2.0f * Qp);
                wd = sqrtf(fmaf(w0, w0, -(sig * sig)));
            }

            float r, a2;
            if (em == 0) { r = exp2f(-sig * LOG2Ef); a2 = exp2f(-2.0f * sig * LOG2Ef); }
            else if (em == 1) { r = expf(-sig); a2 = expf(-2.0f * sig); }
            else { r = exp2f(-sig * LOG2Ef); a2 = r * r; }

            float cw = cosf(wd);
            float a1;
            if (om == 0) a1 = (-2.0f * r) * cw;
            else if (om == 1) a1 = -2.0f * (r * cw);
            else if (om == 2) a1 = (-2.0f * cw) * r;
            else a1 = -2.0f * sqrtf(a2) * cw;

            int u1 = ulpd(a1, PK20[i].a1), u2 = ulpd(a2, PK20[i].a2);
            if (u1 == 0) ex1++;
            if (u2 == 0) ex2++;
            tot += abs(u1) + abs(u2);
        }
        if (ex1 + ex2 > best || ex1 + ex2 >= 38) {
            if (ex1 + ex2 > best) best = ex1 + ex2;
            printf("gm=%d wm=%d qm=%d om=%d em=%d -> a1=%2d/20 a2=%2d/20 tot=%2d\n", gm, wm, qm, om, em, ex1, ex2, tot);
        }
    }
    return 0;
}
