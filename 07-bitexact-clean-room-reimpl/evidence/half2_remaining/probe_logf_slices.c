#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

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
    /* Measure exact bounds on err(r) = internal(1+r) - log(1+r) in narrow slices of r
     * across [-0.008, +0.008] using BOTH diff and non-diff floats!
     * For each slice, find the tightest [lo, hi] for err(r) / r^2! */
    printf("Tight [lo, hi] on (internal(1+r) - log(1+r)) / r^2 in slices across [-0.008, +0.008]:\n");
    for (int k = -32; k < 32; k++) {
        double r0 = k * 0.00025, r1 = (k + 1) * 0.00025;
        uint32_t u0 = f2u((float)(1.0 + r0)), u1 = f2u((float)(1.0 + r1));
        if (u0 == 0x3f800000u) u0++;
        double lo = -1e9, hi = 1e9;
        for (uint32_t u = u0; u < u1; u++) {
            if (u == 0x3f800000u) continue;
            float x = u2f(u), y = logf(x);
            double r = (double)x - 1.0;
            double ex = log((double)x);
            double ylo, yhi;
            y_interval(y, &ylo, &yhi);
            double qlo = (ylo - ex) / (r * r);
            double qhi = (yhi - ex) / (r * r);
            if (qlo > lo) lo = qlo;
            if (qhi < hi) hi = qhi;
        }
        printf("  r=[%+8.5f,%+8.5f] (0x%08x): q in [%+12.5e, %+12.5e] %s\n",
               r0, r1, u0, lo, hi, (lo > hi) ? "SLOPE/JUMP!" : "");
    }

    /* ALSO check tiny r: k = -10..10 in steps of 0.00002 */
    printf("\nUltra-fine near r = 0 ([-0.0002, +0.0002]):\n");
    for (int k = -10; k < 10; k++) {
        double r0 = k * 0.00002, r1 = (k + 1) * 0.00002;
        uint32_t u0 = f2u((float)(1.0 + r0)), u1 = f2u((float)(1.0 + r1));
        double lo = -1e9, hi = 1e9;
        for (uint32_t u = u0; u < u1; u++) {
            if (u == 0x3f800000u) continue;
            float x = u2f(u), y = logf(x);
            double r = (double)x - 1.0;
            double ex = log((double)x);
            double ylo, yhi;
            y_interval(y, &ylo, &yhi);
            double qlo = (ylo - ex) / (r * r);
            double qhi = (yhi - ex) / (r * r);
            if (qlo > lo) lo = qlo;
            if (qhi < hi) hi = qhi;
        }
        printf("  r=[%+9.6f,%+9.6f]: q in [%+12.5e, %+12.5e] %s\n",
               r0, r1, lo, hi, (lo > hi) ? "!" : "");
    }
    return 0;
}
