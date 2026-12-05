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

int main(void) {
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    printf("Current design_peaking (exp2f) per-slot pole ULP diffs (and exact double frac ULP):\n");
    int ex1 = 0, ex2 = 0;
    for (int i = 0; i < N_PK; i++) {
        float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        float G = powf(10.0f, 0.05f * g), A = sqrtf(G), Qp = Q * A;
        float w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
        float sig = w0 / (2.0f * Qp);
        float sw = sig / w0;
        float a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw * sw));
        float a2 = exp2f(-2.0f * sig * LOG2Ef);

        /* Also exact double! */
        double Gd = pow(10.0, (double)g / 20.0), Ad = sqrt(Gd), Qpd = (double)Q * Ad;
        double w0d = 2.0 * PId * (double)f0 / 48000.0;
        double sigd = w0d / (2.0 * Qpd);
        double a1d = -2.0 * exp(-sigd) * cos(sqrt(w0d*w0d - sigd*sigd));
        double a2d = exp(-2.0 * sigd);
        int u1 = ulpd(a1, PK20[i].a1), u2 = ulpd(a2, PK20[i].a2);
        int u1d = ulpd((float)a1d, PK20[i].a1), u2d = ulpd((float)a2d, PK20[i].a2);
        if (u1 == 0) ex1++;
        if (u2 == 0) ex2++;
        printf("Slot %2d (f0=%8.2f Q=%5.3f g=%5.3f): f32=(%+2d,%+2d) f64=(%+2d,%+2d) | ref=(%.9g, %.9g)\n",
               PK20[i].slot, f0, Q, g, u1, u2, u1d, u2d, PK20[i].a1, PK20[i].a2);
    }
    printf("Total f32: a1=%d/20 a2=%d/20\n", ex1, ex2);
    return 0;
}
