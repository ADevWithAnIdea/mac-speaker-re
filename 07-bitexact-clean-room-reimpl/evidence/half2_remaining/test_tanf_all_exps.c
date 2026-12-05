#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double TE[7] = {
    0x1.555555d8dc1e9p-2, 0x1.1110746d26d16p-3, 0x1.ba586aa6c3b53p-5,
    0x1.61eb5070b9904p-6, 0x1.487db0ed7fa04p-7, 0x1.1e9c3e3eedd1p-10,
    0x1.fe5dba2c7dfa6p-9
};
static const double TO[7] = {
    0x1.55559bdd4aaf6p-2, 0x1.10feafb7e6742p-3, 0x1.bd40ccacd483ap-5,
    0x1.464557df921e2p-6, 0x1.cc6d92fb7fd03p-7, -0x1.d933e6d8f8a09p-9,
    0x1.8b8cd69031e46p-8
};
static inline double eval_T15(double r, const double *c) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c[6], c[5]), c[4]), c[3]), c[2]), c[1]), c[0]), r);
}

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double INV_PIO2 = 0x1.45f306dc9c883p-1;
    double PIO2_HI  = 0x1.921fb54442d18p+0;
    double PIO2_LO  = 0x1.1a62633145c07p-54;

    /* 1. Check exact boundary around pi/4 (0x3f490fdb) */
    for (uint32_t u = 0x3f490fd8u; u <= 0x3f490fe0u; u++) {
        float x = u2f(u); double dx = (double)x;
        double ve = eval_T15(dx, TE);
        double r = fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
        double vo = -1.0 / eval_T15(r, TO);
        uint32_t a = f2u(p_tanf(x));
        printf("u=%08x x=%.9f: apple=%08x TE=%08x TO=%08x (%s)\n",
               u, x, a, f2u((float)ve), f2u((float)vo),
               (a == f2u((float)ve)) ? "TE" : ((a == f2u((float)vo)) ? "TO" : "NEITHER"));
    }

    /* 2. Test TO across ALL exponents 1..127 with CW1, CW2, and INVPI_53 table (both mod 2 and shifted!) */
    printf("\n=== TO across exponents 1..127 ===\n");
    for (int e = 1; e <= 127; e += (e < 10 ? 1 : (e < 32 ? 2 : 8))) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d_cw1 = 0, d_cw2 = 0, d_tab = 0, d_tab_alt = 0;
        for (uint32_t k = 0; k < 20000; k++) {
            uint32_t u = base + k * 409;
            float x = u2f(u); double dx = (double)x;
            uint32_t a = f2u(p_tanf(x));
            /* CW1 & CW2 */
            double qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            double r1 = fma(-qd, PIO2_HI, dx);
            double r2 = fma(-qd, PIO2_LO, r1);
            double v1 = (q & 1) ? (-1.0 / eval_T15(r1, TO)) : eval_T15(r1, TO);
            double v2 = (q & 1) ? (-1.0 / eval_T15(r2, TO)) : eval_T15(r2, TO);
            if (f2u((float)v1) != a) d_cw1++;
            if (f2u((float)v2) != a) d_cw2++;
            /* INVPI table (2/pi = 2 * INVPI) */
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double qh = dx * (2.0 * INVPI_HI[idx]);
            double qt = rint(qh);
            int64_t qi = (int64_t)qt;
            double rt = fma(dx, 2.0 * INVPI_LO[idx], qh - qt) * PIO2_HI;
            double vt = (qi & 1) ? (-1.0 / eval_T15(rt, TO)) : eval_T15(rt, TO);
            if (f2u((float)vt) != a) d_tab++;
            /* Also test exact (double)tan reduction: use double rem_pio2 via exact atan(tan(dx)) */
            double rt_ex = atan(tan(dx)); /* in [-pi/2, pi/2] */
            double v_ex = (fabs(rt_ex) > M_PI/4.0)
                ? (-1.0 / eval_T15(rt_ex > 0 ? rt_ex - M_PI/2.0 : rt_ex + M_PI/2.0, TO))
                : eval_T15(rt_ex, TO);
            if (f2u((float)v_ex) != a) d_tab_alt++;
        }
        printf("  exp=%3d: cw1=%5d  cw2=%5d  invpi_tab=%5d  exact_red=%5d / 20k\n",
               e, d_cw1, d_cw2, d_tab, d_tab_alt);
    }
    return 0;
}
