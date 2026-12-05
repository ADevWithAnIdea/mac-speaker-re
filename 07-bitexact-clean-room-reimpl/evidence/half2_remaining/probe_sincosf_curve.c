#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    double (*volatile p_sin)(double) = sin;
    double (*volatile p_cos)(double) = cos;

    double INV_PIO2 = 2.0 / M_PI;
    double PIO2_HI = 0x1.921fb54442d18p+0;
    double PIO2_LO = 0x1.1a62633145c07p-54;

    /* For sinf in [128, 512), measure tight [lo, hi] bounds on (approx - exact) in 16 bins of r in [0, pi/4]
       for q4=0 (sine branch) and q4=1 (cosine branch) */
    double slo[16], shi[16], clo[16], chi[16];
    for (int i = 0; i < 16; i++) { slo[i] = clo[i] = -1.0; shi[i] = chi[i] = 1.0; }

    for (uint32_t u = 0x43000000u; u < 0x44000000u; u += 3) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        if (r < 0) continue;
        int b = (int)(r / (M_PI / 4.0) * 16.0);
        if (b >= 16) b = 15;
        int q4 = (int)(q & 3);
        if (q4 != 0 && q4 != 1) continue;

        float a = p_sinf(x);
        double exact = p_sin(dx);
        /* a is rounded from approx, so approx in [prev_mid, next_mid] */
        float a_up = u2f(f2u(a) + 1);
        float a_dn = u2f(f2u(a) - 1);
        if (a <= 0) continue;
        double hi = 0.5 * ((double)a + (double)a_up) - exact;
        double lo = 0.5 * ((double)a + (double)a_dn) - exact;
        if (q4 == 0) {
            if (lo > slo[b]) slo[b] = lo;
            if (hi < shi[b]) shi[b] = hi;
        } else {
            if (lo > clo[b]) clo[b] = lo;
            if (hi < chi[b]) chi[b] = hi;
        }
    }

    printf("bin   r_mid     S_err [lo, hi]                      C_err [lo, hi]\n");
    for (int b = 0; b < 16; b++) {
        double rm = (b + 0.5) * (M_PI / 4.0) / 16.0;
        printf("%2d  %.5f   [%+.3e, %+.3e]   [%+.3e, %+.3e]\n",
               b, rm, slo[b], shi[b], clo[b], chi[b]);
    }

    /* Also check if cosf at exp=26 has the EXACT SAME error curve as sinf at exp=7! */
    printf("\n--- cosf in [2^26, 2^27) ---\n");
    for (int i = 0; i < 16; i++) { slo[i] = clo[i] = -1.0; shi[i] = chi[i] = 1.0; }
    for (uint32_t u = 0x4c800000u; u < 0x4d000000u; u += 11) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        if (r < 0) continue;
        int b = (int)(r / (M_PI / 4.0) * 16.0);
        if (b >= 16) b = 15;
        int q4 = (int)(q & 3);
        if (q4 != 0 && q4 != 3) continue; /* q4=0 -> +cos(r), q4=3 -> +sin(r) */

        float a = p_cosf(x);
        double exact = p_cos(dx);
        if (a <= 0) continue;
        float a_up = u2f(f2u(a) + 1);
        float a_dn = u2f(f2u(a) - 1);
        double hi = 0.5 * ((double)a + (double)a_up) - exact;
        double lo = 0.5 * ((double)a + (double)a_dn) - exact;
        if (q4 == 3) {
            if (lo > slo[b]) slo[b] = lo;
            if (hi < shi[b]) shi[b] = hi;
        } else {
            if (lo > clo[b]) clo[b] = lo;
            if (hi < chi[b]) chi[b] = hi;
        }
    }
    for (int b = 0; b < 16; b++) {
        double rm = (b + 0.5) * (M_PI / 4.0) / 16.0;
        printf("%2d  %.5f   [%+.3e, %+.3e]   [%+.3e, %+.3e]\n",
               b, rm, slo[b], shi[b], clo[b], chi[b]);
    }
    return 0;
}
