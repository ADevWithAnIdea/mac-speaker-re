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

static inline float eval_s0(float x, const float c[5]) {
    float x2 = x * x;
    float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
    return fmaf(x, x2 * p, x);
}

static inline float eval_s5(float x, const float c[5]) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float p = fmaf(x2, fmaf(x4, fmaf(x2, c[4], c[3]), fmaf(x2, c[2], c[1])), c[0]);
    return fmaf(x, x2 * p, x);
}

static void solve_interval(double xa, double xb, const double init_cd[5], const char *name, int use_s5) {
    printf("\n=== SOLVING %s [%.4f, %.4f) (scheme %s) ===\n", name, xa, xb, use_s5 ? "Estrin-2(s5)" : "Horner(s0)");
    double cd[5];
    for (int k = 0; k < 5; k++) cd[k] = init_cd[k];

    // Collect 200k sample points for fast iteration
    uint32_t u0 = f2u((float)xa), u1 = f2u((float)xb);
    uint32_t stride = (u1 - u0) / 250000;
    if (stride < 1) stride = 1;
    uint32_t *pts_u = malloc(300000 * sizeof(uint32_t));
    uint32_t *pts_y = malloc(300000 * sizeof(uint32_t));
    size_t npts = 0;
    for (uint32_t u = u0; u < u1; u += stride) {
        pts_u[npts] = u;
        pts_y[npts] = f2u(tanhf(u2f(u)));
        npts++;
    }

    // Iterative Newton-style residual fitting on 80 bins!
    for (int iter = 0; iter < 15; iter++) {
        float cf[5];
        for (int k = 0; k < 5; k++) cf[k] = (float)cd[k];

        const int NB = 80;
        double xs[80] = {0}, res[80] = {0};
        uint64_t cnt[80] = {0};
        uint64_t misses = 0;
        for (size_t i = 0; i < npts; i++) {
            float x = u2f(pts_u[i]);
            float y = use_s5 ? eval_s5(x, cf) : eval_s0(x, cf);
            float ref = u2f(pts_y[i]);
            if (f2u(y) != pts_y[i]) misses++;
            int b = (int)(((double)x - xa) / (xb - xa) * NB);
            if (b < 0) b = 0; if (b >= NB) b = NB - 1;
            xs[b] += (double)x;
            res[b] += (double)ref - (double)y;
            cnt[b]++;
        }
        printf("  iter %2d: misses = %6llu / %zu | c = [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
               iter, misses, npts, f2u(cf[0]), f2u(cf[1]), f2u(cf[2]), f2u(cf[3]), f2u(cf[4]));
        if (misses == 0) break;

        // Fit dc[0..4] to res[b] / cnt[b]
        double A[8][8] = {{0}}, bv[8] = {0}, dc[8] = {0};
        for (int b = 0; b < NB; b++) {
            if (cnt[b] == 0) continue;
            double x = xs[b] / cnt[b];
            double r = res[b] / cnt[b];
            double u = x * x, x3 = x * u;
            double basis[5] = {x3, x3*u, x3*u*u, x3*u*u*u, x3*u*u*u*u};
            for (int i = 0; i < 5; i++) {
                bv[i] += basis[i] * r;
                for (int j = 0; j < 5; j++) A[i][j] += basis[i] * basis[j];
            }
        }
        solve_linear(5, A, bv, dc);
        // Apply damped update directly to cd (starting from current float cf to avoid drift!)
        for (int k = 0; k < 5; k++) cd[k] = (double)cf[k] + 0.8 * dc[k];
    }

    // Now search the exact +-2 ULP 5D neighborhood around best float cf!
    float best_c[5];
    for (int k = 0; k < 5; k++) best_c[k] = (float)cd[k];
    uint64_t best_m = npts + 1;
    {
        uint64_t m = 0;
        for (size_t i = 0; i < npts; i++) {
            float y = use_s5 ? eval_s5(u2f(pts_u[i]), best_c) : eval_s0(u2f(pts_u[i]), best_c);
            if (f2u(y) != pts_y[i]) m++;
        }
        best_m = m;
    }

    // 5D +-1 ULP box search (3^5 = 243 combos), repeat until convergence!
    for (int round = 0; round < 10 && best_m > 0; round++) {
        uint32_t base[5];
        for (int k = 0; k < 5; k++) base[k] = f2u(best_c[k]);
        int imp = 0;
        for (int d0 = -1; d0 <= 1; d0++)
        for (int d1 = -1; d1 <= 1; d1++)
        for (int d2 = -1; d2 <= 1; d2++)
        for (int d3 = -1; d3 <= 1; d3++)
        for (int d4 = -1; d4 <= 1; d4++) {
            if (!d0 && !d1 && !d2 && !d3 && !d4) continue;
            float tc[5] = {
                u2f(base[0] + d0), u2f(base[1] + d1), u2f(base[2] + d2),
                u2f(base[3] + d3), u2f(base[4] + d4)
            };
            uint64_t m = 0;
            for (size_t i = 0; i < npts; i++) {
                float y = use_s5 ? eval_s5(u2f(pts_u[i]), tc) : eval_s0(u2f(pts_u[i]), tc);
                if (f2u(y) != pts_y[i]) {
                    m++;
                    if (m >= best_m) break; // early exit!
                }
            }
            if (m < best_m) {
                best_m = m;
                for (int k = 0; k < 5; k++) best_c[k] = tc[k];
                imp = 1;
            }
        }
        printf("  box round %d: best_m = %llu / %zu\n", round, best_m, npts);
        if (!imp) break;
    }

    // Verify EXHAUSTIVELY over ALL float32 in [xa, xb)!
    uint64_t ex_tot = 0, ex_miss = 0;
    for (uint32_t u = u0; u < u1; u++) {
        float x = u2f(u);
        float y = use_s5 ? eval_s5(x, best_c) : eval_s0(x, best_c);
        if (f2u(y) != f2u(tanhf(x))) ex_miss++;
        ex_tot++;
    }
    printf("  EXHAUSTIVE [%.4f, %.4f): misses = %llu / %llu\n", xa, xb, ex_miss, ex_tot);
    for (int k = 0; k < 5; k++)
        printf("    c[%d] = %.9g (0x%08x)\n", k, best_c[k], f2u(best_c[k]));

    free(pts_u); free(pts_y);
}

int main(void) {
    double init1[5] = {-0.333333194215, 0.133327504314, -0.0538792442473, 0.0212195196666, -0.00653657424457};
    double init2[5] = {-0.333318194042, 0.133124838944, -0.0528242936393, 0.0186889558993, -0.00415881655001};

    solve_interval(0.125, 0.50, init1, "INTERVAL 1", 0);
    solve_interval(0.125, 0.50, init1, "INTERVAL 1", 1);
    solve_interval(0.50, 0.75, init2, "INTERVAL 2", 0);
    solve_interval(0.50, 0.75, init2, "INTERVAL 2", 1);
    return 0;
}
