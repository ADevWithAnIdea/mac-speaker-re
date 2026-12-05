#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static void y_interval(float y, double *lo, double *hi) {
    uint32_t uy = f2u(y);
    float prev, next;
    if (y > 0.0f) { prev = u2f(uy - 1); next = u2f(uy + 1); }
    else if (y < 0.0f) { prev = u2f(uy + 1); next = u2f(uy - 1); }
    else { *lo = -ldexp(1.0, -150); *hi = ldexp(1.0, -150); return; }
    *lo = 0.5 * ((double)y + (double)prev);
    *hi = 0.5 * ((double)y + (double)next);
}

int main(void) {
    /* Solve (c2, c3) with c1 = 1.0 on [0x3f800001, 0x3f808000) ONLY (e=0, T[0]=0)! */
    typedef struct { double r, lo, hi; uint32_t u; } Cst;
    Cst *cs = malloc(50000 * sizeof(Cst));
    int nc = 0;
    for (uint32_t u = 0x3f800001u; u < 0x3f808000u; u++) {
        float x = u2f(u), y = logf(x);
        double r = (double)x - 1.0;
        double ex = log((double)x);
        double lo, hi;
        y_interval(y, &lo, &hi);
        double tol = 2e-5 * r * r + 1e-12 * r;
        if (ex - lo < tol || hi - ex < tol) {
            cs[nc].r = r; cs[nc].lo = lo; cs[nc].hi = hi; cs[nc].u = u;
            nc++;
        }
    }
    printf("Positive half-bin [1.0, 1+1/256): %d tight constraints\n", nc);

    double c2_min = 1e9, c2_max = -1e9, c3_min = 1e9, c3_max = -1e9;
    int found = 0;
    double bc2 = 0, bc3 = 0;
    for (int i3 = -5000; i3 <= 5000; i3++) {
        double c3 = 1.0/3.0 + i3 * 1e-7;
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < nc; i++) {
            double r = cs[i].r, r2 = r * r;
            double a = (cs[i].lo - r) / r2 - r * c3;
            double b = (cs[i].hi - r) / r2 - r * c3;
            if (a > lo) lo = a;
            if (b < hi) hi = b;
            if (lo > hi) break;
        }
        if (hi >= lo) {
            found++;
            if (lo < c2_min) c2_min = lo; if (hi > c2_max) c2_max = hi;
            if (c3 < c3_min) c3_min = c3; if (c3 > c3_max) c3_max = c3;
            bc2 = 0.5*(lo + hi); bc3 = c3;
        }
    }
    printf("Feasible (c1=1.0) on [1.0, 1+1/256): %s (%d grid pts)\n", found ? "YES!!" : "NO", found);
    if (found) {
        double c3 = 0.5 * (c3_min + c3_max);
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < nc; i++) {
            double r = cs[i].r, r2 = r * r;
            double a = (cs[i].lo - r) / r2 - r * c3;
            double b = (cs[i].hi - r) / r2 - r * c3;
            if (a > lo) lo = a; if (b < hi) hi = b;
        }
        double c2 = 0.5 * (lo + hi);
        printf("  c2 in [%.15f, %.15f] -> %a (0x%016llx)\n", c2_min, c2_max, c2, (unsigned long long)d2u(c2));
        printf("  c3 in [%.15f, %.15f] -> %a (0x%016llx)\n", c3_min, c3_max, c3, (unsigned long long)d2u(c3));

        /* Test on ALL [0x3f800000, 0x3f808000) (32768 floats) */
        int dp = 0;
        for (uint32_t u = 0x3f800000u; u < 0x3f808000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)fma(r * r, fma(r, c3, c2), r);
            if (f2u(p) != f2u(logf(x))) dp++;
        }
        printf("  Verify [0x3f800000, 0x3f808000): diffs = %d / 32768\n", dp);

        /* NOW TEST ON [0x3f7f0000, 0x3f800000) WITH (-1.0)*LN2 + (LN2 + poly(r))!! */
        const double LN2 = 0x1.62e42fefa39efp-1;
        int dn_direct = 0, dn_ln2_add = 0, dn_ln2_fma = 0, dn_m2 = 0;
        for (uint32_t u = 0x3f7f0000u; u < 0x3f800000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            double poly = fma(r * r, fma(r, c3, c2), r);
            uint32_t ref = f2u(logf(x));
            if (f2u((float)poly) != ref) dn_direct++;
            if (f2u((float)((-LN2) + (LN2 + poly))) != ref) dn_ln2_add++;
            if (f2u((float)fma(-1.0, LN2, LN2 + poly)) != ref) dn_ln2_fma++;
            /* Also test m in [1,2), r = (m - 2.0) * 0.5 == x - 1.0! Same r! */
            /* Test: (-LN2 + LN2_hi) + (poly + LN2_lo)? No, that's exact. Try (poly + LN2) - LN2! */
            if (f2u((float)((poly + LN2) - LN2)) != ref) dn_m2++;
        }
        printf("  Verify [0x3f7f0000, 0x3f800000) (65536 floats):\n");
        printf("    direct=%d  (-LN2)+(LN2+poly)=%d  fma(-1,LN2,LN2+poly)=%d\n",
               dn_direct, dn_ln2_add, dn_ln2_fma);
    }

    free(cs);
    return 0;
}
