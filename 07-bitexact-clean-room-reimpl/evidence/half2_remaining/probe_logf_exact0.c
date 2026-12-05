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
    /* Collect ALL tight constraints in [0x3f7f0000, 0x3f808000) (skip x=1.0)
     * Only keep points where ex is within 1e-5 * r^2 + 1e-10 * |r| of a boundary (to make inner loop super fast),
     * then verify on ALL 98,304 floats! */
    typedef struct { double r, lo, hi; uint32_t u; } Cst;
    Cst *cs = malloc(200000 * sizeof(Cst));
    int nc = 0;
    for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
        if (u == 0x3f800000u) continue;
        float x = u2f(u), y = logf(x);
        double r = (double)x - 1.0;
        double ex = log((double)x);
        double lo, hi;
        y_interval(y, &lo, &hi);
        /* Keep if close to boundary (within 2e-5 * r^2 + 1e-10*|r|) */
        double tol = 2e-5 * r * r + 1e-10 * fabs(r);
        if (ex - lo < tol || hi - ex < tol) {
            cs[nc].r = r; cs[nc].lo = lo; cs[nc].hi = hi; cs[nc].u = u;
            nc++;
        }
    }
    printf("Tight constraints collected: %d\n", nc);

    /* First test if c1 = 1.0 works EXCEPT at 0x3f7ffff4 and 0x3f7ffffe, OR solve (c1, c2, c3) directly! */
    /*Wait: scan c1 in [1 - 1e-11, 1 + 1e-11] and c3 in [1/3, 1/3 + 2e-4]! */
    double bc1 = 1.0, bc2 = -0.5, bc3 = 1.0/3.0;
    int best_viol = nc;
    for (int i1 = -100; i1 <= 20; i1++) {
        double c1 = 1.0 + i1 * 1e-13;
        for (int i3 = 500; i3 <= 1200; i3 += 2) {
            double c3 = 1.0/3.0 + i3 * 1e-7;
            double lo = -1.0, hi = 1.0;
            for (int i = 0; i < nc; i++) {
                double r = cs[i].r;
                double r2 = r * r;
                double a = (cs[i].lo - c1 * r) / r2 - r * c3;
                double b = (cs[i].hi - c1 * r) / r2 - r * c3;
                if (a > lo) lo = a;
                if (b < hi) hi = b;
                if (lo > hi) break;
            }
            if (hi >= lo) {
                best_viol = 0;
                bc1 = c1; bc2 = 0.5*(lo + hi); bc3 = c3;
                goto done_coarse;
            }
        }
    }
done_coarse:
    printf("Feasible with ALL 98,304 constraints (deg-3): %s\n", best_viol == 0 ? "YES!!" : "NO");
    if (best_viol == 0) {
        /* Find EXACT tight bounds of c1, c2, c3! */
        double c1_min = 1e9, c1_max = -1e9, c2_min = 1e9, c2_max = -1e9, c3_min = 1e9, c3_max = -1e9;
        for (int i1 = -100; i1 <= 20; i1++) {
            double c1 = 1.0 + i1 * 1e-13;
            for (int i3 = 500; i3 <= 1200; i3++) {
                double c3 = 1.0/3.0 + i3 * 1e-7;
                double lo = -1.0, hi = 1.0;
                for (int i = 0; i < nc; i++) {
                    double r = cs[i].r, r2 = r * r;
                    double a = (cs[i].lo - c1 * r) / r2 - r * c3;
                    double b = (cs[i].hi - c1 * r) / r2 - r * c3;
                    if (a > lo) lo = a;
                    if (b < hi) hi = b;
                    if (lo > hi) break;
                }
                if (hi >= lo) {
                    if (c1 < c1_min) c1_min = c1; if (c1 > c1_max) c1_max = c1;
                    if (lo < c2_min) c2_min = lo; if (hi > c2_max) c2_max = hi;
                    if (c3 < c3_min) c3_min = c3; if (c3 > c3_max) c3_max = c3;
                }
            }
        }
        printf("  c1 in [1%+.4e, 1%+.4e]\n", c1_min - 1.0, c1_max - 1.0);
        printf("  c2 in [%.14f, %.14f]\n", c2_min, c2_max);
        printf("  c3 in [%.14f, %.14f]\n", c3_min, c3_max);
        /* Verify on ALL 98,304 floats! */
        int d = 0;
        for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
            float x = u2f(u);
            double r = (double)x - 1.0;
            float p = (float)(r * fma(r, fma(r, bc3, bc2), bc1));
            if (f2u(p) != f2u(logf(x))) d++;
        }
        printf("  FULL BIN 0 [0x3f7f0000..0x3f808000) DIFFS = %d / 98304\n", d);
        printf("  bc1=%a (0x%016llx)\n", bc1, (unsigned long long)d2u(bc1));
        printf("  bc2=%a (0x%016llx)\n", bc2, (unsigned long long)d2u(bc2));
        printf("  bc3=%a (0x%016llx)\n", bc3, (unsigned long long)d2u(bc3));
    } else {
        /* Check if c1 is outside [-1e-11, +2e-12] or if degree 2/4 or single-precision! */
        printf("Checking wider c1 in [-1e-7, +1e-7] and c3 in [0.33, 0.34]...\n");
        for (int i1 = -200; i1 <= 200; i1++) {
            double c1 = 1.0 + i1 * 1e-11;
            for (int i3 = -500; i3 <= 500; i3 += 5) {
                double c3 = 1.0/3.0 + i3 * 1e-6;
                double lo = -1.0, hi = 1.0;
                for (int i = 0; i < nc; i++) {
                    double r = cs[i].r, r2 = r * r;
                    double a = (cs[i].lo - c1 * r) / r2 - r * c3;
                    double b = (cs[i].hi - c1 * r) / r2 - r * c3;
                    if (a > lo) lo = a;
                    if (b < hi) hi = b;
                    if (lo > hi) break;
                }
                if (hi >= lo) {
                    printf("  FOUND WIDER: c1=1%+.4e c2=%.12f c3=%.12f\n", c1-1.0, 0.5*(lo+hi), c3);
                    goto end;
                }
            }
        }
        /* Check WHY it's infeasible — print tightest upper/lower bounds on c1*r + c2*r^2 + c3*r^3! */
        printf("Still infeasible! Checking if r is computed differently or poly is degree 2 or f32...\n");
        /* Check diffs of (float)(r - 0.5*r*r + (1.0/3.0)*r*r*r) vs logf(1+r)! */
        int d_t3 = 0, d_t2 = 0, d_f32 = 0;
        for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
            float x = u2f(u), y = logf(x);
            double r = (double)x - 1.0;
            if (f2u((float)(r + r*r*(-0.5 + r*(1.0/3.0)))) != f2u(y)) d_t3++;
            if (f2u((float)(r - 0.5*r*r)) != f2u(y)) d_t2++;
            float rf = x - 1.0f;
            if (f2u(fmaf(rf*rf, fmaf(rf, 1.0f/3.0f, -0.5f), rf)) != f2u(y)) d_f32++;
        }
        printf("  Ref diffs in bin 0: Taylor3_f64=%d  Taylor2_f64=%d  Taylor3_f32=%d\n", d_t3, d_t2, d_f32);
    }
end:
    free(cs);
    return 0;
}
