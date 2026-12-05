#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* Ellipsoid solver for a^T x <= b */
typedef struct { double a[5]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[5][5];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1;
        double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0;
            for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a;
        double Pa[5] = {0};
        double aPa = 0.0;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j];
            aPa += a[i] * Pa[i];
        }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa);
        double alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    double INV_PIO2 = 0x1.45f306dc9c883p-1;
    double PIO2_HI  = 0x1.921fb54442d18p+0;
    double PIO2_LO  = 0x1.1a62633145c07p-54;

    /* Collect constraints for S (q4=0, r>0) and C (q4=1) in [128, 160) */
    int cap = 100000;
    Ineq *sineqs = malloc(cap * sizeof(Ineq));
    Ineq *cineqs = malloc(cap * sizeof(Ineq));
    int ns = 0, nc = 0;

    for (uint32_t u = 0x43000000u; u < 0x43200000u; u += 7) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        int q4 = (int)(q & 3);
        float a = p_sinf(x);
        if (a <= 0.0f) continue;
        float a_up = u2f(f2u(a) + 1);
        float a_dn = u2f(f2u(a) - 1);
        double hi = 0.5 * ((double)a + (double)a_up);
        double lo = 0.5 * ((double)a + (double)a_dn);
        double r2 = r * r;
        if (q4 == 0 && r > 0.02 && ns + 2 <= cap) {
            /* Test S(r) = r + s3*r^3 + s5*r^5 + s7*r^7 (or + s9*r^9) */
            double r3 = r * r2, r5 = r3 * r2, r7 = r5 * r2, r9 = r7 * r2;
            sineqs[ns++] = (Ineq){{ r3, r5, r7, r9, 0 }, hi - r};
            sineqs[ns++] = (Ineq){{ -r3, -r5, -r7, -r9, 0 }, -(lo - r)};
        } else if (q4 == 1 && fabs(r) > 0.02 && nc + 2 <= cap) {
            /* Test C(r) = 1 + c2*r^2 + c4*r^4 + c6*r^6 + c8*r^8 */
            double r4 = r2 * r2, r6 = r4 * r2, r8 = r6 * r2;
            cineqs[nc++] = (Ineq){{ r2, r4, r6, r8, 1.0 }, hi - 1.0};
            cineqs[nc++] = (Ineq){{ -r2, -r4, -r6, -r8, -1.0 }, -(lo - 1.0)};
        }
    }
    printf("Collected ns=%d, nc=%d\n", ns, nc);

    /* Fit S: deg 7 (3 params: s3, s5, s7) */
    {
        double s[5] = { -1.0/6.0, 1.0/120.0, -1.0/5040.0, 0, 0 };
        double rad[5] = { 1e-4, 1e-4, 1e-4, 0, 0 };
        int it = solve_ellipsoid(3, s, rad, sineqs, ns, 20000);
        printf("S deg-7 (s3,s5,s7) it=%d: s3=%a s5=%a s7=%a\n", it, s[0], s[1], s[2]);
    }
    /* Fit S: deg 9 (4 params: s3, s5, s7, s9) */
    {
        double s[5] = { -1.0/6.0, 1.0/120.0, -1.0/5040.0, 1.0/362880.0, 0 };
        double rad[5] = { 1e-4, 1e-4, 1e-4, 1e-4, 0 };
        int it = solve_ellipsoid(4, s, rad, sineqs, ns, 20000);
        printf("S deg-9 (s3..s9)   it=%d: s3=%a s5=%a s7=%a s9=%a\n", it, s[0], s[1], s[2], s[3]);
    }
    /* Fit C: deg 6 (c2, c4, c6) with c0=1 */
    {
        double c[5] = { -0.5, 1.0/24.0, -1.0/720.0, 0, 0 };
        double rad[5] = { 1e-3, 1e-3, 1e-3, 0, 0 };
        int it = solve_ellipsoid(3, c, rad, cineqs, nc, 20000);
        printf("C deg-6 (c0=1)     it=%d: c2=%a c4=%a c6=%a\n", it, c[0], c[1], c[2]);
    }
    /* Fit C: deg 6 + free c0 (c2, c4, c6, dc0) */
    {
        Ineq *ci = malloc(nc * sizeof(Ineq));
        for (int i = 0; i < nc; i++) {
            ci[i].a[0] = cineqs[i].a[0];
            ci[i].a[1] = cineqs[i].a[1];
            ci[i].a[2] = cineqs[i].a[2];
            ci[i].a[3] = cineqs[i].a[4]; /* dc0 */
            ci[i].b = cineqs[i].b;
        }
        double c[5] = { -0.5, 1.0/24.0, -1.0/720.0, 0, 0 };
        double rad[5] = { 1e-3, 1e-3, 1e-3, 1e-5, 0 };
        int it = solve_ellipsoid(4, c, rad, ci, nc, 20000);
        printf("C deg-6 (+dc0)     it=%d: c0=%.17g c2=%a c4=%a c6=%a\n", it, 1.0+c[3], c[0], c[1], c[2]);
        free(ci);
    }
    /* Fit C: deg 8 (c2, c4, c6, c8) */
    {
        double c[5] = { -0.5, 1.0/24.0, -1.0/720.0, 1.0/40320.0, 0 };
        double rad[5] = { 1e-3, 1e-3, 1e-3, 1e-3, 0 };
        int it = solve_ellipsoid(4, c, rad, cineqs, nc, 20000);
        printf("C deg-8 (c0=1)     it=%d: c2=%a c4=%a c6=%a c8=%a\n", it, c[0], c[1], c[2], c[3]);
    }
    /* Fit C: deg 8 + free c0 */
    {
        double c[5] = { -0.5, 1.0/24.0, -1.0/720.0, 1.0/40320.0, 0 };
        double rad[5] = { 1e-3, 1e-3, 1e-3, 1e-3, 1e-5 };
        int it = solve_ellipsoid(5, c, rad, cineqs, nc, 30000);
        printf("C deg-8 (+dc0)     it=%d: c0=%.17g c2=%a c4=%a c6=%a c8=%a\n", it, 1.0+c[4], c[0], c[1], c[2], c[3]);
    }
    return 0;
}
