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
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    /* Test all 8 combos of (A_fma, d_fma, h_fma) AND (r1_order) on PK20, plus DC-gain error on low-freq ch0 slots! */
    for (int mask = 0; mask < 16; mask++) {
        int a_fma = (mask >> 0) & 1;
        int d_fma = (mask >> 1) & 1;
        int h_fma = (mask >> 2) & 1;
        int w_pif = (mask >> 3) & 1;
        int ex_slots = 0, tot = 0, maxu = 0, s18_ok = 0;
        double max_dc_err = 0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;
            float G = powf(10.0f, 0.05f * g), A = sqrtf(G);
            float w0 = w_pif ? (2.0f * PIf * f0 / 48000.0f) : (float)(2.0 * PId * (double)f0 / 48000.0);
            float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;

            float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2);
            float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2);
            float A1f = a_fma ? fmaf(r1, r1, i1 * i1) : (r1 * r1 + i1 * i1);
            float A2f = a_fma ? fmaf(r2, r2, i2 * i2) : (r2 * r2 + i2 * i2);

            float d1 = d_fma ? fmaf(w0, w0, -(w1 * w1)) : (w0 * w0 - w1 * w1);
            float d2 = d_fma ? fmaf(w0, w0, -(w2 * w2)) : (w0 * w0 - w2 * w2);
            float n1 = w0 * w1 * A / Q, k1 = w0 * w1 / (Q * A);
            float n2 = w0 * w2 * A / Q, k2 = w0 * w2 / (Q * A);
            float h1 = h_fma ? sqrtf(fmaf(d1, d1, n1 * n1) / fmaf(d1, d1, k1 * k1))
                             : sqrtf((d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1));
            float h2 = h_fma ? sqrtf(fmaf(d2, d2, n2 * n2) / fmaf(d2, d2, k2 * k2))
                             : sqrtf((d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2));

            double s0d = 1.0 + (double)a1 + (double)a2, M0d = s0d * s0d;
            double M1d = (double)A1f * ((double)h1 * (double)h1);
            double M2d = (double)A2f * ((double)h2 * (double)h2);
            double B1d = M0d - 2.0 * M1d + 2.0 * M2d;
            double B2d = 2.0 * M1d - (4.0 / 3.0) * M0d - (2.0 / 3.0) * M2d;
            double sB1d = sqrt(B1d), Wd = 0.5 * (s0d + sB1d), b1d = 0.5 * (s0d - sB1d);
            double b0d = 0.5 * (Wd + sqrt(Wd * Wd + B2d)), b2d = Wd - b0d;

            float b0 = (float)b0d, b1 = (float)b1d, b2 = (float)b2d;
            int u0 = ulpd(b0, PK20[i].b0), u1 = ulpd(b1, PK20[i].b1), u2 = ulpd(b2, PK20[i].b2);
            if (!u0 && !u1 && !u2) ex_slots++;
            if (PK20[i].slot == 18 && !u0 && !u1 && !u2) s18_ok = 1;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
            double dc_err = fabs(((double)b0 + b1 + b2) / s0d - ((double)PK20[i].b0 + PK20[i].b1 + PK20[i].b2) / s0d);
            if (dc_err > max_dc_err) max_dc_err = dc_err;
        }
        printf("mask=%2d (A=%d d=%d h=%d wp=%d): exact=%d/20 s18=%d tot=%3d max=%2d max_dc=%.3e\n",
               mask, a_fma, d_fma, h_fma, w_pif, ex_slots, s18_ok, tot, maxu, max_dc_err);
    }
    return 0;
}
