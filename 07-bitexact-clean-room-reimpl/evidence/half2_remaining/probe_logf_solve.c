#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

/* Test candidate logf(1+r) = r + r^2*(c2 + r*c3) on [0x3f7f0000, 0x3f808000) ([-1/256, +1/256))
 * Note: in [0.5, 1.0), 1/256 = 0x00010000 (since step is 2^-24).
 *       in [1.0, 2.0), 1/256 = 0x00008000 (since step is 2^-23).
 * So [0x3f7f0000, 0x3f808000) is EXACTLY [1 - 1/256, 1 + 1/256) = 98,304 floats!
 */
typedef struct {
    double r;
    double ex;
    double mid;
    int sgn; /* +1 if oracle > ex_f (so poly >= mid), -1 if oracle < ex_f (so poly <= mid) */
    uint32_t u;
    uint32_t oracle_u;
} DiffPt;

int main(void) {
    /* 1. First verify exact bin boundaries around 1.0:
     *    Check diffs in [0x3f7e8000, 0x3f810000) to see where bin 0 ends on both sides! */
    printf("=== 1. Check bin 0 boundaries around 1.0 (0x3f7e8000 .. 0x3f810000) ===\n");
    for (int side = 0; side < 2; side++) {
        uint32_t lo = side ? 0x3f800000u : 0x3f7e8000u;
        uint32_t hi = side ? 0x3f810000u : 0x3f800000u;
        uint32_t step = side ? 0x00001000u : 0x00002000u;
        for (uint32_t base = lo; base < hi; base += step) {
            int cp = 0, cm = 0;
            for (uint32_t u = base; u < base + step; u++) {
                float x = u2f(u);
                float y = logf(x), exf = (float)log((double)x);
                if (f2u(y) != f2u(exf)) { if (y > exf) cp++; else cm++; }
            }
            printf("  [0x%08x..0x%08x) (r=%+8.5f): +:%3d  -:%3d\n",
                   base, base + step, (double)u2f(base) - 1.0, cp, cm);
        }
    }

    /* 2. Collect all diffs in [0x3f7f0000, 0x3f808000) and solve for (c2, c3) via exact half-plane bounds! */
    DiffPt *pts = malloc(10000 * sizeof(DiffPt));
    int npts = 0;
    for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
        float x = u2f(u);
        float y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            pts[npts].r = (double)x - 1.0;
            pts[npts].ex = ex;
            pts[npts].mid = 0.5 * ((double)y + (double)exf);
            pts[npts].sgn = (y > exf) ? +1 : -1;
            pts[npts].u = u;
            pts[npts].oracle_u = f2u(y);
            npts++;
        }
    }
    printf("\n=== 2. Collected %d diffs in [1 - 1/256, 1 + 1/256) ===\n", npts);

    /* Wait: check if the boundary is 1/256 or 1/128! Let's check with c2 = -0.5 + dc2, c3 = 1/3 + dc3!
     * For each candidate dc3, compute tightest [dc2_min, dc2_max] across all pts! */
    double best_gap = -1e9, best_dc2 = 0, best_dc3 = 0;
    int best_viol = npts;
    for (int i3 = -2000; i3 <= 2000; i3++) {
        double dc3 = i3 * 1e-6;
        double c3 = 1.0 / 3.0 + dc3;
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < npts; i++) {
            double r = pts[i].r;
            double r2 = r * r;
            /* poly = r + r^2 * (c2 + r * c3)
             * poly >= mid  <=>  c2 >= (mid - r) / r^2 - r * c3  (since r^2 > 0) */
            double rhs = (pts[i].mid - r) / r2 - r * c3;
            if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
            else                { if (rhs < hi) hi = rhs; }
        }
        if (hi >= lo) {
            double gap = hi - lo;
            if (gap > best_gap) { best_gap = gap; best_dc2 = 0.5*(lo + hi) + 0.5; best_dc3 = dc3; best_viol = 0; }
        }
    }
    if (best_viol == 0) {
        printf("FEASIBLE 0-VIOLATION SOLUTION FOUND!!\n");
        /* Find full feasible range of dc3 and dc2! */
        double c3_min = 1e9, c3_max = -1e9, c2_min = 1e9, c2_max = -1e9;
        for (int i3 = -20000; i3 <= 20000; i3++) {
            double dc3 = i3 * 1e-7;
            double c3 = 1.0 / 3.0 + dc3;
            double lo = -1.0, hi = 1.0;
            for (int i = 0; i < npts; i++) {
                double r = pts[i].r;
                double rhs = (pts[i].mid - r) / (r * r) - r * c3;
                if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
                else                { if (rhs < hi) hi = rhs; }
            }
            if (hi >= lo) {
                if (c3 < c3_min) c3_min = c3;
                if (c3 > c3_max) c3_max = c3;
                if (lo < c2_min) c2_min = lo;
                if (hi > c2_max) c2_max = hi;
            }
        }
        printf("  c2 in [%.15f, %.15f] (dc2 = %+.10e)\n", c2_min, c2_max, 0.5*(c2_min+c2_max) + 0.5);
        printf("  c3 in [%.15f, %.15f] (dc3 = %+.10e)\n", c3_min, c3_max, 0.5*(c3_min+c3_max) - 1.0/3.0);

        /* Test midpoint (c2, c3) on ALL 98,304 floats in [0x3f7f0000, 0x3f808000)! */
        double c2 = 0.5 * (c2_min + c2_max);
        double c3 = 0.5 * (c3_min + c3_max);
        int diffs = 0;
        for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)fma(r * r, fma(r, c3, c2), r);
            if (f2u(p) != f2u(logf(x))) diffs++;
        }
        printf("  Test on ALL 98,304 floats in [1-1/256, 1+1/256): diffs = %d / 98304\n", diffs);
        printf("  c2 hex = 0x%016llx (%a)\n", (unsigned long long)d2u(c2), c2);
        printf("  c3 hex = 0x%016llx (%a)\n", (unsigned long long)d2u(c3), c3);
    } else {
        printf("No 0-violation deg-3 solution in [1-1/256, 1+1/256)! Let's check tighter range [1-1/512, 1+1/512)!\n");
    }

    free(pts);
    return 0;
}
