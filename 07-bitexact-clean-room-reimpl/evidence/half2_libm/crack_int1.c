#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_horner(float x, const float c[5]) {
    float x2 = x * x;
    float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
    return fmaf(x, x2 * p, x);
}

int main(void) {
    // Print where the 511 diffs on [0.125, 0.50) are!
    float cur[5] = { u2f(0xbeaaaaa6), u2f(0x3e088701), u2f(0xbd5cb05c), u2f(0x3cadd2fd), u2f(0xbbd62454) };
    printf("Misses of cur across [0.125, 0.50):\n");
    for (int b = 0; b < 15; b++) {
        float xa = 0.125f + b * 0.025f, xb = xa + 0.025f;
        uint32_t ua = f2u(xa), ub = f2u(xb);
        uint64_t up = 0, dn = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float y = eval_horner(x, cur);
            float r = tanhf(x);
            if (f2u(y) != f2u(r)) { if (f2u(y) > f2u(r)) up++; else dn++; }
        }
        printf("  [%.3f, %.3f]: up=%4llu dn=%4llu\n", xa, xb, up, dn);
    }

    // Collect ALL 511 diff points + 50,000 random points across [0.125, 0.50)
    // Wait: we have a VERY tight starting point! Every single diff at x < 0.25 means c0 or c1 is off by ~1 ULP!
    // Let's do a direct focused search over:
    //   c0 in {0xbeaaaaa5, 0xbeaaaaa6}
    //   c1 in [0x3e0886fb .. 0x3e088706]
    // and for each (c0, c1), use the EXACT residual on [0.125, 0.50) to solve (c2, c3, c4) directly!
    uint32_t u_lo = f2u(0.125f), u_hi = f2u(0.50f);

    // Build a fast 100k test set (including ALL 511 current diff points!)
    size_t cap = 200000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (uint32_t u = u_lo; u < u_hi; u++) {
        float x = u2f(u);
        uint32_t yr = f2u(tanhf(x));
        if ((u % 170) == 0 || f2u(eval_horner(x, cur)) != yr) {
            if (npts < cap) { pts_u[npts] = u; pts_y[npts] = yr; npts++; }
        }
    }
    printf("Fast set: %zu points (includes ALL 511 current misses!)\n", npts);

    // Try c[0..4] with coordinate + diagonal moves!
    // Wait: first check if c0=0xbeaaaaa5 (remember negative float: -1 in uint32 is LESS NEGATIVE = LARGER!)
    // Actually let's check both u0 in [0xbeaaaaa4..0xbeaaaaa8]!
    // And solve c2,c3,c4 using exact mean of (tanhf(x) - (x + x^3*(c0 + c1*x^2)))!
    const int NB = 60;
    double xs[60], ys[60];
    for (int i = 0; i < NB; i++) {
        double x0 = 0.125 + (0.375 * i) / NB, x1 = 0.125 + (0.375 * (i + 1)) / NB;
        uint32_t ua = f2u((float)x0), ub = f2u((float)x1);
        double sx = 0, se = 0; uint64_t cnt = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            sx += (double)x;
            se += (double)tanhf(x) - tanh((double)x);
            cnt++;
        }
        xs[i] = sx / cnt;
        ys[i] = tanh(xs[i]) + se / cnt;
    }

    uint64_t best_m = 999999;
    float best_c[5] = {0};

    for (uint32_t uc0 = 0xbeaaaaa4u; uc0 <= 0xbeaaaaa8u; uc0++) {
        double c0 = (double)u2f(uc0);
        // Solve c1..c4 for this c0
        // Simple 3x3 or 4x4 LS
        for (uint32_t uc1 = 0x3e0886f8u; uc1 <= 0x3e08870au; uc1++) {
            double c1 = (double)u2f(uc1);
            // Fit c2, c3, c4 via 3x3 normal equations
            double A[3][3] = {{0}}, b[3] = {0};
            for (int i = 0; i < NB; i++) {
                double x = xs[i], u = x*x, x3 = x*u;
                double y = ys[i] - x - x3 * (c0 + u * c1);
                double p0 = x3 * u * u, p1 = p0 * u, p2 = p1 * u;
                double v[3] = {p0, p1, p2};
                for (int r = 0; r < 3; r++) {
                    b[r] += v[r] * y;
                    for (int k = 0; k < 3; k++) A[r][k] += v[r] * v[k];
                }
            }
            // Solve 3x3
            double sol[3];
            for (int i = 0; i < 3; i++) {
                int piv = i;
                for (int j = i + 1; j < 3; j++) if (fabs(A[j][i]) > fabs(A[piv][i])) piv = j;
                for (int k = i; k < 3; k++) { double t = A[i][k]; A[i][k] = A[piv][k]; A[piv][k] = t; }
                double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
                for (int j = i + 1; j < 3; j++) {
                    double f = A[j][i] / A[i][i];
                    for (int k = i; k < 3; k++) A[j][k] -= f * A[i][k];
                    b[j] -= f * b[i];
                }
            }
            for (int i = 2; i >= 0; i--) {
                double s = b[i];
                for (int k = i + 1; k < 3; k++) s -= A[i][k] * sol[k];
                sol[i] = s / A[i][i];
            }
            uint32_t uc2_b = f2u((float)sol[0]);
            for (int d2 = -6; d2 <= 6; d2++) {
                double c2 = (double)u2f(uc2_b + d2);
                // Fit c3, c4 via 2x2
                double a00=0, a01=0, a11=0, b0=0, b1=0;
                for (int i = 0; i < NB; i++) {
                    double x = xs[i], u = x*x, x3 = x*u;
                    double y = ys[i] - x - x3 * (c0 + u * (c1 + u * c2));
                    double p0 = x3 * u*u*u, p1 = p0 * u;
                    a00 += p0*p0; a01 += p0*p1; a11 += p1*p1;
                    b0 += p0*y; b1 += p1*y;
                }
                double det = a00*a11 - a01*a01;
                double c3_est = (a11*b0 - a01*b1) / det;
                uint32_t uc3_b = f2u((float)c3_est);
                for (int d3 = -6; d3 <= 6; d3++) {
                    double c3 = (double)u2f(uc3_b + d3);
                    double num=0, den=0;
                    for (int i = 0; i < NB; i++) {
                        double x = xs[i], u = x*x, x3 = x*u;
                        double y = ys[i] - x - x3 * (c0 + u * (c1 + u * (c2 + u * c3)));
                        double p = x3 * u*u*u*u;
                        num += p*y; den += p*p;
                    }
                    uint32_t uc4_b = f2u((float)(num / den));
                    for (int d4 = -6; d4 <= 6; d4++) {
                        float cf[5] = {(float)c0, (float)c1, (float)c2, (float)c3, u2f(uc4_b + d4)};
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            if (f2u(eval_horner(u2f(pts_u[i]), cf)) != pts_y[i]) {
                                m++;
                                if (m >= best_m) break;
                            }
                        }
                        if (m < best_m) {
                            best_m = m;
                            for (int k = 0; k < 5; k++) best_c[k] = cf[k];
                            printf("  NEW BEST m=%llu: [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                                   best_m, f2u(cf[0]), f2u(cf[1]), f2u(cf[2]), f2u(cf[3]), f2u(cf[4]));
                            if (best_m == 0) goto done;
                        }
                    }
                }
            }
        }
    }
done:
    printf("Checking exhaustive [0.125, 0.50)...\n");
    uint64_t ex = 0;
    for (uint32_t u = u_lo; u < u_hi; u++) {
        if (f2u(eval_horner(u2f(u), best_c)) != f2u(tanhf(u2f(u)))) ex++;
    }
    printf("EXHAUSTIVE [0.125, 0.50): misses = %llu / %u\n", ex, u_hi - u_lo);
    for (int k = 0; k < 5; k++) printf("  c[%d] = %.9g (0x%08x)\n", k, best_c[k], f2u(best_c[k]));
    free(pts_u); free(pts_y);
    return 0;
}
