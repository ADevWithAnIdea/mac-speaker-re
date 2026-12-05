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
    const float LOG2Ef = 1.4426950408889634f;

    /* For every slot, invert oracle (a1, a2) -> implied r_ora = sqrt(a2), wd_ora = acos(-a1/(2*r_ora))
       and compare against w0_d, w0_f, sig_d! */
    printf("Slot | f0       | wd_ora - wd_PId | wd_ora - wd_PIf | r_ora - exp(-sigd) | a1_f32_err\n");
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double r_ora = sqrt(a2);
        double wd_ora = acos(-a1 / (2.0 * r_ora));

        double Gd = pow(10.0, g / 20.0), Ad = sqrt(Gd), Qpd = Q * Ad;
        double w0d = 2.0 * PId * f0 / 48000.0;
        double sigd = w0d / (2.0 * Qpd);
        double wdd = sqrt(w0d*w0d - sigd*sigd);

        double w0f = 2.0 * (double)PIf * f0 / 48000.0;
        double sigf = w0f / (2.0 * Qpd);
        double wdf = sqrt(w0f*w0f - sigf*sigf);

        printf("S%02d  | %8.2f | %+11.3e     | %+11.3e     | %+11.3e        | wd_ora=%.9f w0d=%.9f\n",
               PK20[i].slot, f0, wd_ora - wdd, wd_ora - wdf, r_ora - exp(-sigd), wd_ora, w0d);
    }

    /* Now test w0 = 2*PIf*f0/fs vs 2*PId*f0/fs AND f32/f64 cos/exp2f/sqrtf(a2) AND print everything >= 37/40! */
    printf("\n--- Testing pole formulas (showing >= 37/40) ---\n");
    for (int wm = 0; wm < 8; wm++)
    for (int sm = 0; sm < 6; sm++)
    for (int cm = 0; cm < 4; cm++)
    for (int em = 0; em < 4; em++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        int misses[20], nm = 0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float A = sqrtf(powf(10.0f, 0.05f * g));
            float Qp = Q * A;
            float w0 = 0;
            if (wm == 0) w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
            else if (wm == 1) w0 = 2.0f * PIf * f0 / 48000.0f;
            else if (wm == 2) w0 = 2.0f * PIf * (f0 / 48000.0f);
            else if (wm == 3) w0 = (float)(2.0 * (double)PIf * (double)f0 / 48000.0);
            else if (wm == 4) w0 = (float)(2.0 * PId * (double)f0 * (1.0 / 48000.0));
            else if (wm == 5) w0 = (f0 / 48000.0f) * (2.0f * PIf);
            else if (wm == 6) w0 = (f0 * (1.0f / 48000.0f)) * (2.0f * PIf);
            else w0 = f0 * (float)(2.0 * PId / 48000.0);

            float sig = w0 / (2.0f * Qp);
            float wd = 0;
            if (sm == 0) { float sw = sig / w0; wd = w0 * sqrtf(fmaf(-sw, sw, 1.0f)); }
            else if (sm == 1) { float sw = sig / w0; wd = w0 * sqrtf(1.0f - sw * sw); }
            else if (sm == 2) { wd = sqrtf(fmaf(w0, w0, -(sig * sig))); }
            else if (sm == 3) { wd = sqrtf(w0 * w0 - sig * sig); }
            else if (sm == 4) { float q = 1.0f / (2.0f * Qp); wd = w0 * sqrtf(fmaf(-q, q, 1.0f)); }
            else { wd = (float)sqrt((double)w0*(double)w0 - (double)sig*(double)sig); }

            float cw = (cm == 0) ? cosf(wd) : (cm == 1) ? (float)cos((double)wd)
                     : (cm == 2) ? cosf((float)((double)w0 * sqrt(1.0 - 1.0/(4.0*(double)Qp*(double)Qp))))
                                 : (float)cos((double)w0 * sqrt(1.0 - 1.0/(4.0*(double)Qp*(double)Qp)));
            float r = 0, a1 = 0, a2 = 0;
            if (em == 0) { r = exp2f(-sig * LOG2Ef); a2 = exp2f(-2.0f * sig * LOG2Ef); a1 = -2.0f * r * cw; }
            else if (em == 1) { a2 = exp2f(-2.0f * sig * LOG2Ef); r = sqrtf(a2); a1 = -2.0f * r * cw; }
            else if (em == 2) { r = expf(-sig); a2 = expf(-2.0f * sig); a1 = -2.0f * r * cw; }
            else { r = (float)exp(-(double)sig); a2 = (float)exp(-2.0*(double)sig); a1 = -2.0f * r * cw; }

            int u1 = ulpd(a1, PK20[i].a1), u2 = ulpd(a2, PK20[i].a2);
            if (u1 == 0) ex1++;
            if (u2 == 0) ex2++;
            tot += abs(u1) + abs(u2);
            if (u1 || u2) misses[nm++] = PK20[i].slot;
        }
        if (ex1 + ex2 >= 38) {
            printf("wm=%d sm=%d cm=%d em=%d -> a1=%2d/20 a2=%2d/20 tot=%2d misses:", wm, sm, cm, em, ex1, ex2, tot);
            for (int k = 0; k < nm; k++) printf(" S%d", misses[k]);
            printf("\n");
        }
    }
    return 0;
}
