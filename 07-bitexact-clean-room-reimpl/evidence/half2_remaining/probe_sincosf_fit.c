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

static void polyfit(const double *x, const double *y, int n, int deg, double *c) {
    int m = deg + 1;
    double A[10][11];
    memset(A, 0, sizeof(A));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) s += pow(x[k], i + j);
            A[i][j] = s;
        }
        double s = 0;
        for (int k = 0; k < n; k++) s += y[k] * pow(x[k], i);
        A[i][m] = s;
    }
    for (int i = 0; i < m; i++) {
        int piv = i;
        for (int r = i + 1; r < m; r++)
            if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
        for (int j = i; j <= m; j++) { double t = A[i][j]; A[i][j] = A[piv][j]; A[piv][j] = t; }
        for (int r = 0; r < m; r++) {
            if (r == i) continue;
            double f = A[r][i] / A[i][i];
            for (int j = i; j <= m; j++) A[r][j] -= f * A[i][j];
        }
    }
    for (int i = 0; i < m; i++) c[i] = A[i][m] / A[i][i];
}

int main(void) {
    /* Measure exact internal(r) - exact(r) at 40 narrow slices across [0.05, pi/4] for BOTH sinf and cosf! */
    const int NS = 40;
    double xs_s[40], ys_s[40], xs_c[40], ys_c[40];
    int ns = 0, nc = 0;

    printf("=== Measuring S(r) and C(r) across [0.03, pi/4] ===\n");
    for (int k = 0; k < NS; k++) {
        double r_center = 0.03 + (double)k * (M_PI / 4.0 - 0.035) / (NS - 1);
        uint32_t uc = f2u((float)r_center);
        /* Scan 8192 floats around uc to pinch internal(r) - exact(r) */
        double s_lo = -1e9, s_hi = 1e9;
        double c_lo = -1e9, c_hi = 1e9;
        for (uint32_t u = uc - 4096; u < uc + 4096; u++) {
            float x = u2f(u);
            double xd = (double)x;
            double lo, hi;

            y_interval(sinf(x), &lo, &hi);
            double es = sin(xd);
            if (lo - es > s_lo) s_lo = lo - es;
            if (hi - es < s_hi) s_hi = hi - es;

            y_interval(cosf(x), &lo, &hi);
            double ec = cos(xd);
            if (lo - ec > c_lo) c_lo = lo - ec;
            if (hi - ec < c_hi) c_hi = hi - ec;
        }
        double sm = 0.5 * (s_lo + s_hi);
        double cm = 0.5 * (c_lo + c_hi);
        double r2 = r_center * r_center;
        if (k % 4 == 0)
            printf("  r=%.5f: S_err in [%+.3e,%+.3e] (gap=%.2e) | C_err in [%+.3e,%+.3e] (gap=%.2e)\n",
                   r_center, s_lo, s_hi, s_hi - s_lo, c_lo, c_hi, c_hi - c_lo);
        /* S(r) = sin(r) + sm => (S(r) - r) / r^3 = (sin(r) + sm - r) / r^3 */
        xs_s[ns] = r2;
        ys_s[ns] = (sin(r_center) + sm - r_center) / (r_center * r2);
        ns++;

        /* C(r) = cos(r) + cm => (C(r) - 1) / r^2 = (cos(r) + cm - 1) / r^2 */
        xs_c[nc] = r2;
        ys_c[nc] = (cos(r_center) + cm - 1.0) / r2;
        nc++;
    }

    /* Fit S: deg 2 (s3,s5,s7) and deg 3 (s3,s5,s7,s9) and deg 4! */
    printf("\n=== Fit S(r) = r + r^3 * P(r^2) ===\n");
    for (int deg = 2; deg <= 4; deg++) {
        double coef[10];
        polyfit(xs_s, ys_s, ns, deg, coef);
        double mx = 0;
        for (int i = 0; i < ns; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * xs_s[i] + coef[k];
            double e = fabs((p - ys_s[i]) * pow(xs_s[i], 1.5));
            if (e > mx) mx = e;
        }
        printf("  S deg=%d (odd deg %d): max_residual = %.3e\n", deg, 2*deg+3, mx);
        if (deg == 3) {
            for (int k = 0; k <= deg; k++)
                printf("    s[%d] = %+.16e  (%a, 0x%016llx)\n", 2*k+3, coef[k], coef[k], (unsigned long long)d2u(coef[k]));
            /* Test immediately across [0x38000000, f2u(pi/4)] (stride 16)!! */
            int d = 0, tot = 0;
            uint32_t umax = f2u((float)(M_PI / 4.0));
            for (uint32_t u = 0x38000000u; u < umax; u += 16) {
                float x = u2f(u);
                double r = (double)x, r2 = r * r;
                double p = fma(r2, fma(r2, fma(r2, coef[3], coef[2]), coef[1]), coef[0]);
                float pred = (float)fma(r * r2, p, r);
                if (f2u(pred) != f2u(sinf(x))) d++;
                tot++;
            }
            printf("    Immediate test on [2^-15, pi/4] (stride 16, N=%d): diffs = %d\n", tot, d);
        }
    }

    /* Fit C: deg 2 (c2,c4,c6) and deg 3 (c2,c4,c6,c8) and deg 4! */
    printf("\n=== Fit C(r) = 1 + r^2 * Q(r^2) ===\n");
    for (int deg = 2; deg <= 4; deg++) {
        double coef[10];
        polyfit(xs_c, ys_c, nc, deg, coef);
        double mx = 0;
        for (int i = 0; i < nc; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * xs_c[i] + coef[k];
            double e = fabs((p - ys_c[i]) * xs_c[i]);
            if (e > mx) mx = e;
        }
        printf("  C deg=%d (even deg %d): max_residual = %.3e\n", deg, 2*deg+2, mx);
        if (deg == 3) {
            for (int k = 0; k <= deg; k++)
                printf("    c[%d] = %+.16e  (%a, 0x%016llx)\n", 2*k+2, coef[k], coef[k], (unsigned long long)d2u(coef[k]));
            int d = 0, tot = 0;
            uint32_t umax = f2u((float)(M_PI / 4.0));
            for (uint32_t u = 0x38000000u; u < umax; u += 16) {
                float x = u2f(u);
                double r = (double)x, r2 = r * r;
                double p = fma(r2, fma(r2, fma(r2, coef[3], coef[2]), coef[1]), coef[0]);
                float pred = (float)fma(r2, p, 1.0);
                if (f2u(pred) != f2u(cosf(x))) d++;
                tot++;
            }
            printf("    Immediate test on [2^-15, pi/4] (stride 16, N=%d): diffs = %d\n", tot, d);
        }
    }

    return 0;
}
