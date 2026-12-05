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
    /* 1. Find EXACT feasible box for (c1, c2, c3) on ALL 98,304 floats in [0x3f7f0000, 0x3f808000)! */
    typedef struct { double r, mid; int sgn; uint32_t u; } Pt;
    Pt *pts = malloc(10000 * sizeof(Pt));
    int npts = 0;
    for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            pts[npts].r = (double)x - 1.0;
            pts[npts].mid = 0.5 * ((double)y + (double)exf);
            pts[npts].sgn = (y > exf) ? +1 : -1;
            pts[npts].u = u;
            npts++;
        }
    }
    printf("Total diff pts in [0x3f7f0000, 0x3f808000): %d\n", npts);

    /* Wait: first check if c1 != 1.0 gives a 0-violation solution across ALL npts (including 0x3f7ffff4 and 0x3f7ffffe)! */
    double c1_lo = 1e9, c1_hi = -1e9;
    double c2_lo = 1e9, c2_hi = -1e9;
    double c3_lo = 1e9, c3_hi = -1e9;
    int found = 0;
    double best_c1 = 1.0, best_c2 = -0.5, best_c3 = 1.0/3.0;
    for (int i1 = -200; i1 <= 50; i1++) {
        double c1 = 1.0 + i1 * 1e-12;
        for (int i3 = 0; i3 <= 1500; i3 += 2) {
            double c3 = 1.0/3.0 + i3 * 1e-7;
            double lo = -1.0, hi = 1.0;
            for (int i = 0; i < npts; i++) {
                double r = pts[i].r;
                double rhs = (pts[i].mid - c1 * r) / (r * r) - r * c3;
                if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
                else                { if (rhs < hi) hi = rhs; }
                if (lo > hi) break;
            }
            if (hi >= lo) {
                found++;
                if (c1 < c1_lo) c1_lo = c1; if (c1 > c1_hi) c1_hi = c1;
                if (lo < c2_lo) c2_lo = lo; if (hi > c2_hi) c2_hi = hi;
                if (c3 < c3_lo) c3_lo = c3; if (c3 > c3_hi) c3_hi = c3;
                best_c1 = c1; best_c2 = 0.5*(lo + hi); best_c3 = c3;
            }
        }
    }
    printf("Feasible points found: %d\n", found);
    if (found) {
        printf("  c1 in [1 + %+.4e, 1 + %+.4e]\n", c1_lo - 1.0, c1_hi - 1.0);
        printf("  c2 in [%.14f, %.14f]\n", c2_lo, c2_hi);
        printf("  c3 in [%.14f, %.14f]\n", c3_lo, c3_hi);

        /* Test midpoint of feasible box on ALL 98,304 floats of [0x3f7f0000, 0x3f808000) AND extend to [0x3f7e8000, 0x3f810000)! */
        double c1 = 0.5 * (c1_lo + c1_hi);
        double c2 = 0.5 * (c2_lo + c2_hi);
        double c3 = 0.5 * (c3_lo + c3_hi);
        /* Ensure (c1, c2, c3) is inside the polygon: recompute c2 from (c1, c3) */
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < npts; i++) {
            double r = pts[i].r;
            double rhs = (pts[i].mid - c1 * r) / (r * r) - r * c3;
            if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
            else                { if (rhs < hi) hi = rhs; }
        }
        c2 = 0.5 * (lo + hi);
        printf("  Chosen: c1=%a (0x%016llx)\n", c1, (unsigned long long)d2u(c1));
        printf("          c2=%a (0x%016llx)\n", c2, (unsigned long long)d2u(c2));
        printf("          c3=%a (0x%016llx)\n", c3, (unsigned long long)d2u(c3));

        int d_bin0 = 0;
        for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)(r * fma(r, fma(r, c3, c2), c1));
            if (f2u(p) != f2u(logf(x))) d_bin0++;
        }
        printf("  Test on ALL 98,304 floats in [0x3f7f0000, 0x3f808000): diffs = %d\n", d_bin0);

        /* Find EXACT lower & upper boundaries of bin 0!! */
        uint32_t first_lo_diff = 0, first_hi_diff = 0;
        for (uint32_t u = 0x3f7fffffu; u >= 0x3f7e0000u; u--) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)(r * fma(r, fma(r, c3, c2), c1));
            if (f2u(p) != f2u(logf(x))) { first_lo_diff = u; break; }
        }
        for (uint32_t u = 0x3f800000u; u < 0x3f810000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)(r * fma(r, fma(r, c3, c2), c1));
            if (f2u(p) != f2u(logf(x))) { first_hi_diff = u; break; }
        }
        printf("  Bin 0 exact span: first_lo_diff=0x%08x (%.7f)  first_hi_diff=0x%08x (%.7f)\n",
               first_lo_diff, u2f(first_lo_diff), first_hi_diff, u2f(first_hi_diff));
    }

    free(pts);
    return 0;
}
