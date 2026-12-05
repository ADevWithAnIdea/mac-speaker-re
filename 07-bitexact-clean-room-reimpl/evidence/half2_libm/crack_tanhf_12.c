#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void solve_linear(int n, double A[12][12], double b[12], double x[12]) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        for (int j = i + 1; j < n; j++)
            if (fabs(A[j][i]) > fabs(A[piv][i])) piv = j;
        for (int k = i; k < n; k++) { double t = A[i][k]; A[i][k] = A[piv][k]; A[piv][k] = t; }
        double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
        for (int j = i + 1; j < n; j++) {
            double f = A[j][i] / A[i][i];
            for (int k = i; k < n; k++) A[j][k] -= f * A[i][k];
            b[j] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[i][k] * x[k];
        x[i] = s / A[i][i];
    }
}

static inline float eval_scheme(float x, const float c[5], int scheme) {
    float x2 = x * x;
    float x3 = x * x2;
    float x4 = x2 * x2;
    float p;
    switch (scheme) {
        case 0: // Horner: fmaf(x, x2 * P(x2), x)
            p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
            return fmaf(x, x2 * p, x);
        case 1: // Horner: fmaf(x3, P(x2), x)
            p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
            return fmaf(x3, p, x);
        case 2: // Horner: x + x3 * P(x2)
            p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
            return x + x3 * p;
        case 3: // Estrin-1: (c0 + c1*x2) + x4*((c2 + c3*x2) + c4*x4), fmaf(x, x2*p, x)
            p = fmaf(x4, fmaf(x4, c[4], fmaf(x2, c[3], c[2])), fmaf(x2, c[1], c[0]));
            return fmaf(x, x2 * p, x);
        case 4: // Estrin-1: fmaf(x3, p, x)
            p = fmaf(x4, fmaf(x4, c[4], fmaf(x2, c[3], c[2])), fmaf(x2, c[1], c[0]));
            return fmaf(x3, p, x);
        case 5: // Estrin-2: c0 + x2*(c1 + c2*x2 + x4*(c3 + c4*x2)), fmaf(x, x2*p, x)
            p = fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]);
            return fmaf(x, x2 * p, x);
        case 6: // Estrin-2: fmaf(x3, p, x)
            p = fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]);
            return fmaf(x3, p, x);
        case 7: // Even-odd split: (c0 + x4*(c2 + c4*x4)) + x2*(c1 + c3*x4), fmaf(x, x2*p, x)
            p = fmaf(x2, fmaf(x4, c[3], c[1]), fmaf(x4, fmaf(x4, c[4], c[2]), c[0]));
            return fmaf(x, x2 * p, x);
        case 8: // Even-odd split: fmaf(x3, p, x)
            p = fmaf(x2, fmaf(x4, c[3], c[1]), fmaf(x4, fmaf(x4, c[4], c[2]), c[0]));
            return fmaf(x3, p, x);
        case 9: { // Estrin on full x * (1 + x2*(c0 + x2*(...))) = fmaf(x, p, x) where p = x2*(...)
            float p0 = fmaf(x2, c[1], c[0]);
            float p1 = fmaf(x2, c[3], c[2]);
            p = fmaf(x4, fmaf(x4, c[4], p1), p0);
            float q = x2 * p;
            return x + x * q;
        }
        case 10: { // fmaf(x, fmaf(x2, ...), x) with p = c0*x2 + x4*(...)
            float x6 = x4 * x2;
            p = fmaf(x2, c[0], fmaf(x4, fmaf(x2, c[2], c[1]), x6 * fmaf(x2, c[4], c[3])));
            return fmaf(x, p, x);
        }
        case 11: { // No FMA Horner: x + x3*(c0 + x2*(c1 + ...))
            p = c[0] + x2 * (c[1] + x2 * (c[2] + x2 * (c[3] + x2 * c[4])));
            return x + x3 * p;
        }
        case 12: { // Horner starting from 1.0f: x * fmaf(x2, P(x2), 1.0f)
            p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
            return x * fmaf(x2, p, 1.0f);
        }
        case 13: { // Estrin starting from 1.0f: x * fmaf(x2, P(x2), 1.0f)
            p = fmaf(x4, fmaf(x4, c[4], fmaf(x2, c[3], c[2])), fmaf(x2, c[1], c[0]));
            return x * fmaf(x2, p, 1.0f);
        }
        case 14: { // Estrin-2 starting from 1.0f: x * fmaf(x2, P, 1.0f)
            p = fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]);
            return x * fmaf(x2, p, 1.0f);
        }
        case 15: { // Double evaluation!
            double xd = (double)x, xd2 = xd * xd;
            double pd = (double)c[0] + xd2 * ((double)c[1] + xd2 * ((double)c[2] + xd2 * ((double)c[3] + xd2 * (double)c[4])));
            return (float)(xd + xd * xd2 * pd);
        }
        default: return 0.0f;
    }
}

static void crack_interval(double xa, double xb, const char *name) {
    printf("\n=== CRACKING %s [%.4f, %.4f) ===\n", name, xa, xb);
    // 1. Fit 5 coefficients via least squares on 120 bins
    const int NB = 120;
    double xs[120], ys[120];
    double step = (xb - xa) / NB;
    for (int i = 0; i < NB; i++) {
        double x0 = xa + i * step, x1 = x0 + step;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double se = 0, sx = 0; uint64_t cnt = 0;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u);
            se += (double)tanhf(x) - tanh((double)x);
            sx += (double)x;
            cnt++;
        }
        xs[i] = sx / cnt;
        ys[i] = tanh(xs[i]) + se / cnt;
    }
    double A[12][12] = {{0}}, b[12] = {0}, cd[12] = {0};
    for (int i = 0; i < NB; i++) {
        double x = xs[i], u = x * x;
        double target = (ys[i] - x) / (x * u);
        double w = x * u;
        double basis[5] = {1.0, u, u*u, u*u*u, u*u*u*u};
        for (int r = 0; r < 5; r++) {
            b[r] += w * w * basis[r] * target;
            for (int col = 0; col < 5; col++) A[r][col] += w * w * basis[r] * basis[col];
        }
    }
    solve_linear(5, A, b, cd);
    float cf[5];
    printf("Least-squares coeffs:\n");
    for (int k = 0; k < 5; k++) {
        cf[k] = (float)cd[k];
        printf("  c[%d] = %.12g  (float: %.9g = 0x%08x)\n", k, cd[k], cf[k], f2u(cf[k]));
    }

    // 2. Test all 16 evaluation schemes on 200k points in [xa, xb)!
    uint32_t u0 = f2u((float)xa), u1 = f2u((float)xb);
    uint32_t stride = (u1 - u0) / 200000;
    if (stride < 1) stride = 1;
    uint32_t *pts_u = malloc(250000 * sizeof(uint32_t));
    uint32_t *pts_y = malloc(250000 * sizeof(uint32_t));
    size_t npts = 0;
    for (uint32_t u = u0; u < u1; u += stride) {
        pts_u[npts] = u;
        pts_y[npts] = f2u(tanhf(u2f(u)));
        npts++;
    }

    int best_s = 0; uint64_t best_m = npts + 1;
    for (int s = 0; s < 16; s++) {
        uint64_t m = 0;
        for (size_t i = 0; i < npts; i++) {
            float y = eval_scheme(u2f(pts_u[i]), cf, s);
            if (f2u(y) != pts_y[i]) m++;
        }
        printf("  scheme %2d: misses = %6llu / %zu (%.4f%%)\n", s, m, npts, 100.0 * m / npts);
        if (m < best_m) { best_m = m; best_s = s; }
    }

    // Also test coordinate refinement on best_s!
    printf("Refining scheme %d...\n", best_s);
    uint32_t uc[5];
    for (int k = 0; k < 5; k++) uc[k] = f2u(cf[k]);
    int32_t dstep = 2048;
    while (dstep >= 1) {
        int imp = 0;
        for (int k = 0; k < 5; k++) {
            for (int dir = -1; dir <= 1; dir += 2) {
                float tc[5];
                for (int j = 0; j < 5; j++) tc[j] = u2f(uc[j]);
                tc[k] = u2f(uc[k] + dir * dstep);
                uint64_t m = 0;
                for (size_t i = 0; i < npts; i++) {
                    if (f2u(eval_scheme(u2f(pts_u[i]), tc, best_s)) != pts_y[i]) m++;
                }
                if (m < best_m) { best_m = m; uc[k] += dir * dstep; imp = 1; }
            }
        }
        if (!imp) dstep >>= 1;
    }
    printf("After refining scheme %d: misses = %llu / %zu\n", best_s, best_m, npts);
    for (int k = 0; k < 5; k++) printf("  c[%d] = %.9g (0x%08x)\n", k, u2f(uc[k]), uc[k]);

    free(pts_u); free(pts_y);
}

int main(void) {
    crack_interval(0.125, 0.50, "INTERVAL 1 [0.125, 0.50)");
    crack_interval(0.50, 0.75, "INTERVAL 2 [0.50, 0.75)");
    return 0;
}
