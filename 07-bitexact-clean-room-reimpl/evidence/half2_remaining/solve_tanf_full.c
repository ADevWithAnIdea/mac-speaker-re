#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[8]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[8][8]; memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1; double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0; for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a; double Pa[8] = {0}, aPa = 0.0;
        for (int i = 0; i < d; i++) { for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j]; aPa += a[i] * Pa[i]; }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa), alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

static inline double eval_T15(double r, const double *c) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, c[6], c[5]), c[4]), c[3]), c[2]), c[1]), c[0]), r);
}

int main(void) {
    float (*volatile p_tanf)(float) = tanf;
    double INV_PIO2 = 0x1.45f306dc9c883p-1;
    double PIO2_HI  = 0x1.921fb54442d18p+0;
    double PIO2_LO  = 0x1.1a62633145c07p-54;
    double PI_D     = 0x1.921fb54442d18p+1;

    double te[8] = {
        0x1.555555e3572b4p-2, 0x1.111072bd1b83fp-3, 0x1.ba58a6e79c9eep-5,
        0x1.61e8fed66cefp-6,  0x1.488ae9fcc7168p-7, 0x1.1e0143d1d2e3bp-10,
        0x1.fe89b2bec5425p-9, 0
    };
    double to[8] = {
        0x1.55559bb9db807p-2, 0x1.10feb6c882b74p-3, 0x1.bd3fd194a057ep-5,
        0x1.464dac0bbaa3ap-6, 0x1.cc4908a5f44d1p-7, -0x1.d894ad0121a37p-9,
        0x1.8b6adbbee512ap-8, 0
    };

    int cap = 150000;
    Ineq *ie = malloc(cap * sizeof(Ineq));
    Ineq *io = malloc(cap * sizeof(Ineq));
    int ne = 0, no = 0;

    /* Round 0..2 tightening on FULL [0.005, pi/4] and FULL [pi/4, pi/2] */
    for (int rnd = 0; rnd < 3; rnd++) {
        int de = 0;
        for (uint32_t u = 0x3ba3d70au; u <= 0x3f490fdbu; u++) {
            float x = u2f(u); double r = (double)x;
            double v = eval_T15(r, te);
            float a = p_tanf(x);
            int isd = (f2u((float)v) != f2u(a));
            if (isd) de++;
            if ((isd || (rnd == 0 && (u & 0xfff) == 0)) && ne + 2 <= cap) {
                double hi_v = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
                double lo_v = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
                if (isd || v < lo_v + 1e-10 || v > hi_v - 1e-10) {
                    double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2, r15=r13*r2;
                    ie[ne++] = (Ineq){{ r3, r5, r7, r9, r11, r13, r15, 0 }, hi_v - r};
                    ie[ne++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, -r15, 0 }, -(lo_v - r)};
                }
            }
        }
        printf("T15_even rnd %d: diffs=%d / 61,159,634 (ne=%d)\n", rnd, de, ne);
        if (de == 0) break;
        double rad[8] = { 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-2, 0 };
        int it = solve_ellipsoid(7, te, rad, ie, ne, 150000);
        printf("  LP it=%d\n", it);
        if (it < 0) break;
    }
    printf("Final T15_even:\n");
    for (int i = 0; i < 7; i++) printf("  te%d = %a\n", 2*i+3, te[i]);

    for (int rnd = 0; rnd < 3; rnd++) {
        int d_o = 0;
        for (uint32_t u = 0x3f490fdcu; u <= 0x3fc90fdau; u++) {
            float x = u2f(u); double dx = (double)x;
            double r = -fma(-1.0, PIO2_LO, fma(-1.0, PIO2_HI, dx));
            double v = 1.0 / eval_T15(r, to);
            float a = p_tanf(x);
            int isd = (f2u((float)v) != f2u(a));
            if (isd) d_o++;
            if ((isd || (rnd == 0 && (u & 0x3ff) == 0)) && no + 2 <= cap && r > 1e-4) {
                double hi_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)-1)));
                double lo_v = 1.0 / (0.5 * ((double)a + (double)u2f(f2u(a)+1)));
                double tv = eval_T15(r, to);
                if (isd || tv < lo_v + 1e-10 || tv > hi_v - 1e-10) {
                    double r2=r*r, r3=r*r2, r5=r3*r2, r7=r5*r2, r9=r7*r2, r11=r9*r2, r13=r11*r2, r15=r13*r2;
                    io[no++] = (Ineq){{ r3, r5, r7, r9, r11, r13, r15, 0 }, hi_v - r};
                    io[no++] = (Ineq){{ -r3, -r5, -r7, -r9, -r11, -r13, -r15, 0 }, -(lo_v - r)};
                }
            }
        }
        printf("T15_odd  rnd %d: diffs=%d / 8,388,607 (no=%d)\n", rnd, d_o, no);
        if (d_o == 0) break;
        double rad[8] = { 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-2, 0 };
        int it = solve_ellipsoid(7, to, rad, io, no, 150000);
        printf("  LP it=%d\n", it);
        if (it < 0) break;
    }
    printf("Final T15_odd:\n");
    for (int i = 0; i < 7; i++) printf("  to%d = %a\n", 2*i+3, to[i]);

    /* 3. Now test tanf across ALL exponents 1..127 with CW2 vs INVPI_53 table! */
    printf("\n=== Testing tanf range reduction across exponents 1..127 ===\n");
    for (int e = 1; e <= 127; e += (e < 10 ? 1 : (e < 32 ? 2 : 16))) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d_cw1 = 0, d_cw2 = 0, d_tab = 0;
        for (uint32_t k = 0; k < 20000; k++) {
            uint32_t u = base + k * 409;
            float x = u2f(u); double dx = (double)x;
            uint32_t a = f2u(p_tanf(x));
            /* CW1 & CW2 */
            double qd = rint(dx * INV_PIO2);
            int64_t q = (int64_t)qd;
            double r1 = fma(-qd, PIO2_HI, dx);
            double r2 = fma(-qd, PIO2_LO, r1);
            double v1 = (q & 1) ? (-1.0 / eval_T15(r1, to)) : eval_T15(r1, te);
            double v2 = (q & 1) ? (-1.0 / eval_T15(r2, to)) : eval_T15(r2, te);
            if (f2u((float)v1) != a) d_cw1++;
            if (f2u((float)v2) != a) d_cw2++;
            /* INVPI table (2/pi = 2 * INVPI) */
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double qh = dx * (2.0 * INVPI_HI[idx]);
            double qt = rint(qh);
            int64_t qi = (int64_t)qt;
            double rt = fma(dx, 2.0 * INVPI_LO[idx], qh - qt) * PIO2_HI;
            double vt = (qi & 1) ? (-1.0 / eval_T15(rt, to)) : eval_T15(rt, te);
            if (f2u((float)vt) != a) d_tab++;
        }
        printf("  exp=%3d: cw1=%5d  cw2=%5d  invpi_tab=%5d / 20k\n", e, d_cw1, d_cw2, d_tab);
    }
    return 0;
}
