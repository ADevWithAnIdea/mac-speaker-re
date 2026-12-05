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
    /* Collect ALL tight constraints across [0x3f7f8000, 0x40000000) (bin 0 neg half + all 128 bins of [1,2))! */
    double invc_tab[129], T_tab[129];
    for (int j = 0; j <= 128; j++) {
        double cj = 1.0 + (double)j * 0x1.0p-7;
        invc_tab[j] = 1.0 / cj;
        T_tab[j] = log(cj);
    }

    typedef struct { double r, lo, hi, T; uint32_t u; } Cst;
    Cst *cs = malloc(200000 * sizeof(Cst));
    int nc = 0;

    /* Current approx c2, c3 */
    double c2_0 = -0x1.0000603134f48p-1;
    double c3_0 =  0x1.555657b3d466ap-2;

    for (uint32_t u = 0x3f7f8000u; u < 0x40000000u; u++) {
        if (u == 0x3f800000u) continue;
        float x = u2f(u), y = logf(x);
        double r, T;
        if (u < 0x3f800000u) {
            r = (double)x - 1.0;
            T = 0.0;
        } else {
            uint32_t mant = u & 0x007fffffu;
            int j = (int)((mant + 0x00008000u) >> 16);
            r = fma((double)x, invc_tab[j], -1.0);
            T = T_tab[j];
        }
        double pred = T + fma(r * r, fma(r, c3_0, c2_0), r);
        double lo, hi;
        y_interval(y, &lo, &hi);
        /* Keep if pred is within 5e-7 * r^2 + 1e-13 of boundary, OR if diff! */
        double tol = 2e-6 * r * r + 1e-13;
        if (f2u((float)pred) != f2u(y) || pred - lo < tol || hi - pred < tol) {
            if (nc < 200000 && fabs(r) > 1e-8) {
                cs[nc].r = r; cs[nc].lo = lo; cs[nc].hi = hi; cs[nc].T = T; cs[nc].u = u;
                nc++;
            }
        }
    }
    printf("Collected %d ultra-tight constraints across [0x3f7f8000, 0x40000000)\n", nc);

    /* Sweep c3 around 1/3 (including below 1/3 and above 1/3!) */
    double c2_min = 1e9, c2_max = -1e9, c3_min = 1e9, c3_max = -1e9;
    int found = 0;
    double best_c2 = 0, best_c3 = 0;
    for (int i3 = -5000; i3 <= 5000; i3++) {
        double c3 = 1.0/3.0 + i3 * 1e-8;
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < nc; i++) {
            double r = cs[i].r, r2 = r * r;
            double a = (cs[i].lo - cs[i].T - r) / r2 - r * c3;
            double b = (cs[i].hi - cs[i].T - r) / r2 - r * c3;
            if (a > lo) lo = a;
            if (b < hi) hi = b;
            if (lo > hi) break;
        }
        if (hi >= lo) {
            found++;
            if (lo < c2_min) c2_min = lo; if (hi > c2_max) c2_max = hi;
            if (c3 < c3_min) c3_min = c3; if (c3 > c3_max) c3_max = c3;
            best_c2 = 0.5*(lo + hi); best_c3 = c3;
        }
    }
    printf("0-violation feasible points: %d\n", found);
    if (found) {
        double c3 = 0.5 * (c3_min + c3_max);
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < nc; i++) {
            double r = cs[i].r, r2 = r * r;
            double a = (cs[i].lo - cs[i].T - r) / r2 - r * c3;
            double b = (cs[i].hi - cs[i].T - r) / r2 - r * c3;
            if (a > lo) lo = a; if (b < hi) hi = b;
        }
        double c2 = 0.5 * (lo + hi);
        printf("  c2 in [%.16f, %.16f] -> %a (0x%016llx)\n", c2_min, c2_max, c2, (unsigned long long)d2u(c2));
        printf("  c3 in [%.16f, %.16f] -> %a (0x%016llx)\n", c3_min, c3_max, c3, (unsigned long long)d2u(c3));

        /* Check FULL [0x3f7f8000, 0x40000000) (8,421,376 floats)!! */
        int d_full = 0;
        for (uint32_t u = 0x3f7f8000u; u < 0x40000000u; u++) {
            float x = u2f(u);
            double r, T;
            if (u < 0x3f800000u) { r = (double)x - 1.0; T = 0.0; }
            else {
                int j = (int)(((u & 0x007fffffu) + 0x00008000u) >> 16);
                r = fma((double)x, invc_tab[j], -1.0);
                T = T_tab[j];
            }
            float p = (float)(T + fma(r * r, fma(r, c3, c2), r));
            if (f2u(p) != f2u(logf(x))) d_full++;
        }
        printf("  FULL [0x3f7f8000, 0x40000000) DIFFS = %d / 8421376\n", d_full);
    } else {
        /* Print the conflicting constraint pair! */
        double c3 = 1.0/3.0;
        double lo = -1.0, hi = 1.0;
        int ilo = -1, ihi = -1;
        for (int i = 0; i < nc; i++) {
            double r = cs[i].r, r2 = r * r;
            double a = (cs[i].lo - cs[i].T - r) / r2 - r * c3;
            double b = (cs[i].hi - cs[i].T - r) / r2 - r * c3;
            if (a > lo) { lo = a; ilo = i; }
            if (b < hi) { hi = b; ihi = i; }
        }
        printf("  At c3=1/3: lo=%.12f (0x%08x r=%+.6f) > hi=%.12f (0x%08x r=%+.6f)\n",
               lo, cs[ilo].u, cs[ilo].r, hi, cs[ihi].u, cs[ihi].r);
        /* Also test deg-3 WITHOUT the 2 tiny points 0x3f7fffc8, 0x3f7fffd8, AND check why those 2 failed! */
        for (int i = 0; i < nc; i++) {
            if (cs[i].u == 0x3f7fffc8u || cs[i].u == 0x3f7fffd8u) {
                double r = cs[i].r;
                printf("  Special 0x%08x: r=%+.8e lo-r=%+.6e hi-r=%+.6e -> c2 in [%.10f, %.10f]\n",
                       cs[i].u, r, cs[i].lo - r, cs[i].hi - r,
                       (cs[i].lo - r)/(r*r), (cs[i].hi - r)/(r*r));
            }
        }
    }

    free(cs);
    return 0;
}
