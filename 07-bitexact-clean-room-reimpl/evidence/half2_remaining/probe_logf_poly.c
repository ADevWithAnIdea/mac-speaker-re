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
    /* 1. Check ALL floats in [0x3f7fff00, 0x3f800100] (very tiny |r| <= 1.5e-5) for logf(x) vs r - 0.5*r^2! */
    printf("=== 1. Tiny |r| around 1.0: logf(1+r) diffs vs (float)log(1+r) ===\n");
    for (uint32_t u = 0x3f7fff00u; u <= 0x3f800100u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double r = (double)x - 1.0;
            double mid = 0.5 * ((double)y + (double)exf);
            printf("  0x%08x (r=%+11.4e): y=0x%08x ex=0x%08x sgn=%+d mid-ex=%+11.3e /r=%+.3e /r^2=%+.3e\n",
                   u, r, f2u(y), f2u(exf), y > exf ? 1 : -1, mid - ex, (mid-ex)/r, (mid-ex)/(r*r));
        }
    }

    /* 2. Check logf(x) = (float)fma(r, fma(r, c3, c2), r) OR r*(c1 + r*(c2 + r*c3)) on [0x3f7f0000, 0x3f808000)!
     *    First IGNORE |r| < 1e-4 to see if (c2, c3) gives 0 diffs on [1e-4, 0.0039] and [-0.0039, -1e-4]! */
    typedef struct { double r, mid; int sgn; uint32_t u; } Pt;
    Pt *pts = malloc(10000 * sizeof(Pt));
    int npts = 0;
    for (uint32_t u = 0x3f7f0000u; u < 0x3f808000u; u++) {
        float x = u2f(u), y = logf(x);
        double ex = log((double)x);
        float exf = (float)ex;
        if (f2u(y) != f2u(exf)) {
            double r = (double)x - 1.0;
            if (fabs(r) < 1e-4) continue;
            pts[npts].r = r;
            pts[npts].mid = 0.5 * ((double)y + (double)exf);
            pts[npts].sgn = (y > exf) ? +1 : -1;
            pts[npts].u = u;
            npts++;
        }
    }
    printf("\n=== 2. Solve (c2, c3) on |r| in [1e-4, 1/256] (%d diff pts) ===\n", npts);
    /* Wait: earlier we only scanned dc3 in [-0.002, +0.002]! Let's check wider dc3 AND also check deg-2 vs deg-3! */
    int min_viol = npts;
    double best_c2 = 0, best_c3 = 0;
    for (int i3 = -5000; i3 <= 5000; i3++) {
        double c3 = 1.0 / 3.0 + i3 * 1e-6;
        /* Count violations at optimal c2 (check median / lo-hi) */
        double lo = -1.0, hi = 1.0;
        for (int i = 0; i < npts; i++) {
            double r = pts[i].r;
            double rhs = (pts[i].mid - r) / (r * r) - r * c3;
            if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
            else                { if (rhs < hi) hi = rhs; }
        }
        if (hi >= lo) {
            min_viol = 0; best_c2 = 0.5*(lo + hi); best_c3 = c3; break;
        }
    }
    printf("  deg-3 (c1=1) feasible on [1e-4, 1/256]: %s (c2=%.12f, c3=%.12f)\n",
           min_viol == 0 ? "YES" : "NO", best_c2, best_c3);

    /* If NO, check WHY: find the worst conflicting pair of constraints for c3 = 1/3 + 1.5e-4! */
    if (min_viol != 0) {
        for (int deg_test = 0; deg_test < 1; deg_test++) {
            double c3 = 1.0 / 3.0 + 1.5e-4;
            double lo = -1.0, hi = 1.0;
            int ilo = -1, ihi = -1;
            for (int i = 0; i < npts; i++) {
                double r = pts[i].r;
                double rhs = (pts[i].mid - r) / (r * r) - r * c3;
                if (pts[i].sgn > 0 && rhs > lo) { lo = rhs; ilo = i; }
                if (pts[i].sgn < 0 && rhs < hi) { hi = rhs; ihi = i; }
            }
            printf("  At c3=1/3+1.5e-4: lo=%.9f (0x%08x r=%+.6f) > hi=%.9f (0x%08x r=%+.6f)\n",
                   lo, pts[ilo].u, pts[ilo].r, hi, pts[ihi].u, pts[ihi].r);
        }
        /* ALSO check ONLY positive r in [1e-4, 0.0038] vs ONLY negative r in [-0.0038, -1e-4]! */
        for (int side = 0; side < 2; side++) {
            int ok = 0;
            double bc2 = 0, bc3 = 0;
            for (int i3 = -10000; i3 <= 10000; i3++) {
                double c3 = 1.0 / 3.0 + i3 * 1e-6;
                double lo = -1.0, hi = 1.0;
                for (int i = 0; i < npts; i++) {
                    if (side == 0 && pts[i].r < 0) continue;
                    if (side == 1 && pts[i].r > 0) continue;
                    double r = pts[i].r;
                    double rhs = (pts[i].mid - r) / (r * r) - r * c3;
                    if (pts[i].sgn > 0) { if (rhs > lo) lo = rhs; }
                    else                { if (rhs < hi) hi = rhs; }
                }
                if (hi >= lo) { ok = 1; bc2 = 0.5*(lo+hi); bc3 = c3; break; }
            }
            printf("  side %s ONLY: feasible=%s (c2=%.10f, c3=%.10f)\n",
                   side == 0 ? "r>0" : "r<0", ok ? "YES" : "NO", bc2, bc3);
        }
        /* WAIT A SECOND! Check if logf uses a SINGLE-PRECISION polynomial or DOUBLE-PRECISION deg-2/3/4
         * by testing polynomial in r = (x-1) AND in t = (x-1)/(x+1) on BOTH sides! */
        int ok_t = 0;
        for (int i3 = -5000; i3 <= 5000; i3++) {
            double c3 = 2.0 / 3.0 + i3 * 1e-6;
            double lo = -1.0, hi = 1.0;
            for (int i = 0; i < npts; i++) {
                double x = 1.0 + pts[i].r;
                double t = (x - 1.0) / (x + 1.0);
                /* 2*t + c3*t^3 vs mid -> wait t is odd! */
                double err = pts[i].mid - (2.0 * t + c3 * t * t * t);
                double rhs = err / (t * t * t * t * t);
                if ((pts[i].sgn > 0) == (t > 0)) { if (rhs > lo) lo = rhs; }
                else                             { if (rhs < hi) hi = rhs; }
            }
            if (hi >= lo) { ok_t = 1; printf("  ODD POLY in t=(x-1)/(x+1) FEASIBLE! c3=%.10f c5=%.6f\n", c3, 0.5*(lo+hi)); break; }
        }
        if (!ok_t) printf("  Odd poly in t=(x-1)/(x+1): NOT feasible\n");
    }

    free(pts);
    return 0;
}
