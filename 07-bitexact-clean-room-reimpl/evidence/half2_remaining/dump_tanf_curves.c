#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* Measure exact value of tanf(x) at ~80 clean points on [0.05, pi/4] and ~80 points on [pi/4, pi/2 - 0.02]
   using narrow bins of width 0.002 to bracket (tanf - tan) to ~1e-11! */
int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double (*volatile p_tan)(double) = tan;

    FILE *f1 = fopen("/tmp/tan_q0.txt", "w");
    for (int i = 0; i < 150; i++) {
        double x0 = 0.03 + i * (0.753 / 150.0);
        double x1 = x0 + 0.001;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double lo = -1, hi = 1;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u), a = p_tanf(x);
            double ex = p_tan((double)x);
            double h = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - ex;
            double l = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - ex;
            if (l > lo) lo = l; if (h < hi) hi = h;
        }
        if (hi >= lo - 1e-10)
            fprintf(f1, "%.10f %.12e %.12e\n", 0.5*(x0+x1), lo, hi);
    }
    fclose(f1);

    FILE *f2 = fopen("/tmp/tan_q1.txt", "w");
    for (int i = 0; i < 150; i++) {
        double r0 = 0.03 + i * (0.753 / 150.0);
        double x1 = M_PI/2.0 - r0;
        double x0 = x1 - 0.001;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double lo = -1, hi = 1;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u), a = p_tanf(x);
            double r = M_PI/2.0 - (double)x;
            double a_hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
            double a_lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
            /* r * (tanf - cot(r)) */
            double h = r * (a_hi - 1.0/p_tan(r));
            double l = r * (a_lo - 1.0/p_tan(r));
            if (l > lo) lo = l; if (h < hi) hi = h;
        }
        if (hi >= lo - 1e-10)
            fprintf(f2, "%.10f %.12e %.12e\n", r0 + 0.0005, lo, hi);
    }
    fclose(f2);
    printf("Wrote /tmp/tan_q0.txt and /tmp/tan_q1.txt\n");
    return 0;
}
