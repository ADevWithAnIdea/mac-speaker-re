#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void solve_linear(int n, double A[8][8], double b[8], double x[8]) {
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

static inline float eval_poly(float x, const float c[5], int mode) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float p;
    if (mode == 0) {
        // Pure Horner
        p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
    } else if (mode == 1) {
        // Estrin-2: c0 + x2 * ((c1 + c2*x2) + x4 * (c3 + c4*x2))
        p = fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]);
    } else if (mode == 2) {
        // Partial Estrin: c0 + x2*(c1 + x2*(c2 + x2*(c3 + x2*c4))) -> wait same as 0
        // Try: (c0 + c1*x2) + x4*(c2 + x2*(c3 + c4*x2))
        p = fmaf(x4, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), fmaf(x2, c[1], c[0]));
    } else if (mode == 3) {
        // c0 + x2*(c1 + x2*((c2 + c3*x2) + c4*x4))
        p = fmaf(x2, fmaf(x2, fmaf(x4, c[4], fmaf(x2, c[3], c[2])), c[1]), c[0]);
    } else if (mode == 4) {
        // c0 + x2*(c1 + x4*(c3 + c4*x2) + x2*c2) -> fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]) (same as 1)
        // Try: no-FMA inner Horner, FMA outer
        p = c[0] + x2 * (c[1] + x2 * (c[2] + x2 * (c[3] + x2 * c[4])));
    } else {
        // mode 5: fmaf(x, x2 * p, x) with c[0..4] evaluated via Estrin-1: (c0+c1*x2) + x4*((c2+c3*x2) + c4*x4)
        p = fmaf(x4, fmaf(x4, c[4], fmaf(x2, c[3], c[2])), fmaf(x2, c[1], c[0]));
    }
    return fmaf(x, x2 * p, x);
}

// Given exact binned means (xs[i], ys[i]) for i=0..NB-1, fit remaining c[k0..4] with c[0..k0-1] fixed!
static void fit_remaining(int NB, const double *xs, const double *ys, int k0, double c[5]) {
    int dim = 5 - k0;
    double A[8][8] = {{0}}, bv[8] = {0}, sol[8] = {0};
    for (int i = 0; i < NB; i++) {
        double x = xs[i], u = x * x, x3 = x * u;
        double y = ys[i] - x;
        double pk = x3;
        for (int k = 0; k < k0; k++) { y -= c[k] * pk; pk *= u; }
        double basis[5];
        for (int k = 0; k < dim; k++) { basis[k] = pk; pk *= u; }
        for (int r = 0; r < dim; r++) {
            bv[r] += basis[r] * y;
            for (int col = 0; col < dim; col++) A[r][col] += basis[r] * basis[col];
        }
    }
    solve_linear(dim, A, bv, sol);
    for (int k = 0; k < dim; k++) c[k0 + k] = sol[k];
}

static void lattice_crack(double xa, double xb, const char *name, int mode) {
    printf("\n=== LATTICE CRACK %s [%.4f, %.4f) mode %d ===\n", name, xa, xb, mode);
    // 1. Compute exact binned means over ALL float32 in [xa, xb) (120 bins)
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

    // Collect 20,000 fast validation points across [xa, xb)
    uint32_t u0 = f2u((float)xa), u1 = f2u((float)xb);
    uint32_t stride = (u1 - u0) / 20000;
    if (stride < 1) stride = 1;
    uint32_t pts_u[25000], pts_y[25000];
    size_t npts = 0;
    for (uint32_t u = u0; u < u1; u += stride) {
        pts_u[npts] = u;
        pts_y[npts] = f2u(tanhf(u2f(u)));
        npts++;
    }

    // Initial unconstrained LS fit
    double c_init[5] = {0};
    fit_remaining(NB, xs, ys, 0, c_init);

    uint64_t best_m = npts + 1;
    float best_c[5] = {0};

    // Babai lattice enumeration:
    // d0 in [-5, +5], d1 in [-3, +3], d2 in [-2, +2], d3 in [-2, +2], d4 in [-2, +2]
    uint32_t u0_base = f2u((float)c_init[0]);
    for (int d0 = -5; d0 <= 5; d0++) {
        double c1[5];
        c1[0] = (double)u2f(u0_base + d0);
        fit_remaining(NB, xs, ys, 1, c1);
        uint32_t u1_base = f2u((float)c1[1]);
        for (int d1 = -2; d1 <= 2; d1++) {
            double c2[5];
            c2[0] = c1[0];
            c2[1] = (double)u2f(u1_base + d1);
            fit_remaining(NB, xs, ys, 2, c2);
            uint32_t u2_base = f2u((float)c2[2]);
            for (int d2 = -2; d2 <= 2; d2++) {
                double c3[5];
                c3[0] = c2[0]; c3[1] = c2[1];
                c3[2] = (double)u2f(u2_base + d2);
                fit_remaining(NB, xs, ys, 3, c3);
                uint32_t u3_base = f2u((float)c3[3]);
                for (int d3 = -2; d3 <= 2; d3++) {
                    double c4[5];
                    c4[0] = c3[0]; c4[1] = c3[1]; c4[2] = c3[2];
                    c4[3] = (double)u2f(u3_base + d3);
                    fit_remaining(NB, xs, ys, 4, c4);
                    uint32_t u4_base = f2u((float)c4[4]);
                    for (int d4 = -2; d4 <= 2; d4++) {
                        float cf[5] = {
                            (float)c4[0], (float)c4[1], (float)c4[2], (float)c4[3],
                            u2f(u4_base + d4)
                        };
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            if (f2u(eval_poly(u2f(pts_u[i]), cf, mode)) != pts_y[i]) {
                                m++;
                                if (m >= best_m) break;
                            }
                        }
                        if (m < best_m) {
                            best_m = m;
                            for (int k = 0; k < 5; k++) best_c[k] = cf[k];
                        }
                    }
                }
            }
        }
    }
    printf("  Best on %zu pts: misses = %llu\n", npts, best_m);
    for (int k = 0; k < 5; k++) printf("    c[%d] = %.9g (0x%08x)\n", k, best_c[k], f2u(best_c[k]));

    // Check exhaustive if best_m < 100!
    if (best_m < 500) {
        uint64_t ex_m = 0, ex_t = 0;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u);
            if (f2u(eval_poly(x, best_c, mode)) != f2u(tanhf(x))) ex_m++;
            ex_t++;
        }
        printf("  EXHAUSTIVE [%.4f, %.4f): misses = %llu / %llu\n", xa, xb, ex_m, ex_t);
    }
}

int main(void) {
    for (int m = 0; m < 6; m++) lattice_crack(0.125, 0.50, "INTERVAL 1", m);
    for (int m = 0; m < 6; m++) lattice_crack(0.50, 0.75, "INTERVAL 2", m);
    return 0;
}
