#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* 1. Find the EXACT sub-interval boundaries of logf in [1.0, 1.0625) by looking at ALL diffs vs (float)log((double)x)!
     *    At each diff x, we get an inequality:
     *      if logf(x) < ex_f: internal(x) <= midpoint(logf(x), ex_f) < ex(x)  => err(x) < mid - ex < 0!
     *      if logf(x) > ex_f: internal(x) >= midpoint(logf(x), ex_f) > ex(x)  => err(x) > mid - ex > 0!
     *    Let's plot the sign and lower bound of err(x) across [0x3f800000, 0x3f840000) (first 4/128 = 1/32)! */
    printf("=== 1. logf diffs in [0x3f800000, 0x3f840000) (1.0 .. 1.03125) ===\n");
    for (uint32_t u = 0x3f800000u; u < 0x3f840000u; u++) {
        float x = u2f(u);
        float y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double mid = 0.5 * ((double)y + (double)exf);
            double bnd = mid - ex; /* err(x) is on the same side of bnd as (y - exf) */
            int sgn = (y > exf) ? +1 : -1;
            /* Only print every 3rd or near boundaries */
            printf("  0x%08x (m=%.7f, m-1=%.6f): sgn=%+d bnd=%+11.3e\n",
                   u, x, (double)x - 1.0, sgn, bnd);
        }
    }

    /* 2. Check logf(x) for x = 1 + r on [1.0, 1.0039] (first half-bin of N=128) to pin c2, c3!
     *    Collect upper & lower bounds on (internal(1+r) - r) / r^2! */
    printf("\n=== 2. Pin (internal(1+r) - (r - 0.5*r^2 + r^3/3)) / r^2 on [0x3f800001, 0x3f808000) ===\n");
    double max_neg_dc2 = -1.0, min_pos_dc2 = 1.0;
    int cnt_lo = 0, cnt_hi = 0;
    for (uint32_t u = 0x3f800001u; u < 0x3f808000u; u++) {
        float x = u2f(u);
        float y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double r = (double)x - 1.0;
            double mid = 0.5 * ((double)y + (double)exf);
            double bnd = mid - ex;
            /* err(r) ~ dc2 * r^2 + dc3 * r^3 + 0.25 * r^4 (if deg-3 poly!) */
            double ratio = (bnd - 0.25 * r * r * r * r) / (r * r);
            if (y < exf) { /* err <= bnd => dc2 <= ratio */
                if (ratio < min_pos_dc2) min_pos_dc2 = ratio;
                cnt_lo++;
            } else { /* err >= bnd => dc2 >= ratio */
                if (ratio > max_neg_dc2) max_neg_dc2 = ratio;
                cnt_hi++;
            }
        }
    }
    printf("  In [1.0, 1.00390625): cnt_lo(y<ex)=%d cnt_hi(y>ex)=%d, dc2_upper=%.8e, dc2_lower=%.8e\n",
           cnt_lo, cnt_hi, min_pos_dc2, max_neg_dc2);

    /* 3. Also check logf diffs in [0.996, 1.0) (0x3f7f0000 .. 0x3f800000)! */
    printf("\n=== 3. logf diffs in [0x3f7f0000, 0x3f800000) (0.99609 .. 1.0) ===\n");
    int shown = 0;
    for (uint32_t u = 0x3f7f0000u; u < 0x3f800000u; u++) {
        float x = u2f(u);
        float y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double mid = 0.5 * ((double)y + (double)exf);
            double bnd = mid - ex;
            double r = (double)x - 1.0;
            int sgn = (y > exf) ? +1 : -1;
            if (shown < 25)
                printf("  0x%08x (r=%+9.6f): sgn=%+d bnd=%+11.3e bnd/r^2=%+.4e\n",
                       u, r, sgn, bnd, bnd / (r * r));
            shown++;
        }
    }
    printf("Total diffs in [0x3f7f0000, 0x3f800000): %d\n", shown);
    return 0;
}
