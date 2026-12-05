#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Test what vvlog2f(1 + r) does for small r = 2^-12 .. 2^-5 where error is smooth and clear!
 * Better yet: use MIDPOINT VERNIER!
 * For a float output y, find the exact input x where vvlog2f(x) flips from y to y+1ulp!
 * That measures the INTERNAL pre-rounded value of vvlog2f(x) to ~50 bits of precision!! */
static double measure_vvlog2_exact(uint32_t u_approx) {
    float x0 = u2f(u_approx), y0;
    int one = 1;
    vvlog2f(&y0, &x0, &one);
    uint32_t uy0 = f2u(y0);
    /* Walk forward until output changes */
    uint32_t u = u_approx;
    float y;
    do {
        u++;
        float x = u2f(u);
        vvlog2f(&y, &x, &one);
    } while (f2u(y) == uy0 && u < u_approx + 100);
    /* Midpoint between u-1 and u corresponds to midpoint between y0 and y! */
    double xm = 0.5 * ((double)u2f(u - 1) + (double)u2f(u));
    double ym = 0.5 * ((double)y0 + (double)y);
    return ym - log2(xm);
}

int main(void) {
    /*Wait: slope of log2(x) near 1 is 1.44, and ULP(y) near 0.03 is 2^-28 while ULP(x) is 2^-23!
     * So each step of x changes y by ~46 ULPs! Instead, we want x where y is near 0.25 or 1.0 (where dy/dx is small),
     * OR we can just measure vvlog2f(1 + r) at r = k * 2^-12 and fit (vvlog2f(1+r) - log2(1+r))! */
    printf("Measure vvlog2f(x) - log2(x) directly for small r around 1.0 (x = 1 + k*2^-10):\n");
    for (int k = -32; k <= 64; k += 2) {
        if (k == 0) continue;
        float x = 1.0f + (float)k * ldexpf(1.0f, -10);
        float y;
        int one = 1;
        vvlog2f(&y, &x, &one);
        double ex = log2((double)x);
        double ulp = ldexp(1.0, (int)(f2u(y) >> 23 & 0xff) - 127 - 23);
        printf("  r=%+9.6f (0x%08x): err=%+11.4e (%+6.3f ulp)\n",
               (double)x - 1.0, f2u(x), (double)y - ex, ((double)y - ex) / ulp);
    }

    /* NOW: test if vvlog2f(1+r) uses a polynomial in r = m-1 with DOUBLE-PRECISION or SINGLE-PRECISION?
     * Check avg_err on [1.0, 1.0625] with LARGE window (4096 floats) at r = 0.001..0.062! */
    printf("\nLarge-window (2048 floats) avg_err on [0x3f800000, 0x3f880000]:\n");
    float xs[2048], ys[2048];
    int n = 2048;
    for (uint32_t u = 0x3f800800u; u < 0x3f880000u; u += 0x00004000u) {
        for (int k = 0; k < n; k++) xs[k] = u2f(u + k);
        vvlog2f(ys, xs, &n);
        double s = 0;
        for (int k = 0; k < n; k++) s += (double)ys[k] - log2((double)xs[k]);
        double r = (double)u2f(u + n/2) - 1.0;
        printf("  0x%08x r=%.6f: avg_err=%+11.4e\n", u, r, s / n);
    }
    return 0;
}
