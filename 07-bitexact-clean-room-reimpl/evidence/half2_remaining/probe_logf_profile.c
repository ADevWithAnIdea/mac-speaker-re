#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

int main(void) {
    /* 1. Print those 2 '+' diffs in [0x3f7fe000, 0x3f800000) and the exact boundary in [0x3f808000, 0x3f809000)! */
    printf("=== 1. '+' diffs in [0x3f7fe000, 0x3f800000) ===\n");
    for (uint32_t u = 0x3f7fe000u; u < 0x3f800000u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf) && y > exf) {
            double mid = 0.5 * ((double)y + (double)exf);
            double r = (double)x - 1.0;
            printf("  0x%08x (r=%+.8f): y=0x%08x ex=0x%08x mid-ex=%+.4e (mid-ex)/r=%+.4e\n",
                   u, r, f2u(y), f2u(exf), mid - ex, (mid - ex) / r);
        }
    }

    printf("\n=== 2. Exact boundary in [0x3f808000, 0x3f809000) ===\n");
    for (uint32_t u = 0x3f808000u; u < 0x3f809400u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            int sgn = (y > exf) ? +1 : -1;
            double mid = 0.5 * ((double)y + (double)exf);
            if (u >= 0x3f808800u && u < 0x3f809200u)
                printf("  0x%08x (m=%.7f): sgn=%+d mid-ex=%+.3e\n", u, x, sgn, mid - ex);
        }
    }

    /* 3. Check exact boundary in [0x3f7ee000, 0x3f7f2000) too! */
    printf("\n=== 3. Exact boundary in [0x3f7ee000, 0x3f7f2000) ===\n");
    for (uint32_t u = 0x3f7ef000u; u < 0x3f7f1000u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            int sgn = (y > exf) ? +1 : -1;
            double mid = 0.5 * ((double)y + (double)exf);
            printf("  0x%08x (m=%.7f): sgn=%+d mid-ex=%+.3e\n", u, x, sgn, mid - ex);
        }
    }

    /* 4. Check ALL 2307 diffs in [0x3f7f0000, 0x3f808000) with 3-param poly:
     *    r * (c1 + r * (c2 + r * c3))  OR  r + r^2 * (c2 + r * c3) with wider dc3!
     *    First check the 1D range of (mid - (r - 0.5*r^2 + r^3/3)) / r^2 vs r! */
    printf("\n=== 4. Profile of err(r) / r^2 across [0x3f7f0000, 0x3f808800) ===\n");
    for (int k = -8; k <= 8; k++) {
        double r_lo = k * 0.0005, r_hi = (k + 1) * 0.0005;
        uint32_t u_lo = f2u((float)(1.0 + r_lo));
        uint32_t u_hi = f2u((float)(1.0 + r_hi));
        double max_lo = -1e9, min_hi = 1e9;
        int np = 0, nm = 0;
        for (uint32_t u = u_lo; u < u_hi; u++) {
            float x = u2f(u), y = logf(x);
            double ex = log((double)x);
            float exf = (float)ex;
            if (f2u(y) != f2u(exf)) {
                double r = (double)x - 1.0;
                if (fabs(r) < 1e-6) continue;
                double mid = 0.5 * ((double)y + (double)exf);
                /* Q(r) = (internal - ex) / r^2 */
                double q = (mid - ex) / (r * r);
                if (y > exf) { if (q > max_lo) max_lo = q; np++; }
                else         { if (q < min_hi) min_hi = q; nm++; }
            }
        }
        printf("  r in [%+7.4f,%+7.4f]: +:%3d(>%+11.4e)  -:%3d(<%+11.4e)\n",
               r_lo, r_hi, np, np ? max_lo : 0.0, nm, nm ? min_hi : 0.0);
    }

    return 0;
}
