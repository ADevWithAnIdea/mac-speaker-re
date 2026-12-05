#include <Accelerate/Accelerate.h>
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

int main(void) {
    const double LN2 = 0.693147180559945309417232121458176568;
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));
    float *ye = malloc(CHUNK * sizeof(float));

    // 1. Check vvexpm1f(u) vs vvexpf(u) - 1.0f for u in [0.35, 18.0] AND find exact k=0 -> k=1 breakpoint!
    printf("=== 1. VVEXPM1F(u) vs VVEXPF(u) - 1.0f ===\n");
    {
        uint32_t u0 = f2u(0.35f), u1 = f2u(18.0f);
        uint64_t tot = 0, d = 0;
        int shown = 0;
        for (uint32_t u = u0; u < u1; u += CHUNK) {
            int k = (u1 - u < (uint32_t)CHUNK) ? (int)(u1 - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            vvexpf(ye, in, &k);
            for (int i = 0; i < k; i++) {
                float pred = ye[i] - 1.0f;
                if (f2u(pred) != f2u(ym[i])) {
                    d++;
                    if (shown < 10) {
                        printf("  diff u=0x%08x (%.8g): vvexpf-1=0x%08x vvexpm1f=0x%08x (diff=%+d)\n",
                               u + i, in[i], f2u(pred), f2u(ym[i]), (int32_t)f2u(pred) - (int32_t)f2u(ym[i]));
                        shown++;
                    }
                }
                tot++;
            }
        }
        printf("  [0.35, 18.0]: diffs = %llu / %llu (%.4f%%)\n", d, tot, 100.0 * d / tot);
    }

    // 2. Find exact breakpoint near ln(2)/2 = 0.34657359
    printf("\n=== 2. EXACT BREAKPOINT NEAR ln(2)/2 = 0.34657359 ===\n");
    {
        uint32_t u0 = f2u(0.3465f), u1 = f2u(0.34665f);
        int k = (int)(u1 - u0);
        for (int i = 0; i < k; i++) in[i] = u2f(u0 + i);
        vvexpm1f(ym, in, &k);
        int last_small = 0, first_big = 0;
        for (int i = 0; i < k; i++) {
            double ref = expm1((double)in[i]);
            float rf = (float)ref;
            int32_t du = abs((int32_t)f2u(ym[i]) - (int32_t)f2u(rf));
            if (du >= 2 && first_big == 0) first_big = i;
        }
        // Print around first_big
        int a = (first_big > 15) ? first_big - 15 : 0;
        int b = (first_big + 15 < k) ? first_big + 15 : k;
        for (int i = a; i < b; i++) {
            double ref = expm1((double)in[i]);
            float rf = (float)ref;
            int32_t du = (int32_t)f2u(ym[i]) - (int32_t)f2u(rf);
            printf("  u=0x%08x (%.9f, u/ln2=%.9f): ym=0x%08x rf=0x%08x du=%+d\n",
                   u0 + i, in[i], (double)in[i] / LN2, f2u(ym[i]), f2u(rf), du);
        }
    }

    // 3. Fit polynomial P(u) = u + u^2 * (c2 + c3*u + c4*u^2 + ...) to vvexpm1f(u) on [-0.346, +0.346]!
    printf("\n=== 3. FITTING POLYNOMIAL TO VVEXPM1F(u) ON [-0.346, +0.346] ===\n");
    const int NB = 140;
    double xs[140], ys[140];
    int nbins = 0;
    for (int i = 0; i < NB; i++) {
        double xa = -0.345 + 0.690 * i / NB;
        double xb = -0.345 + 0.690 * (i + 1) / NB;
        if (fabs(xa) < 0.005 || fabs(xb) < 0.005) continue;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        if (xa < 0) { uint32_t t = ua; ua = ub; ub = t; }
        double se = 0, sx = 0; uint64_t cnt = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int j = 0; j < k; j++) in[j] = u2f(u + j);
            vvexpm1f(ym, in, &k);
            for (int j = 0; j < k; j++) {
                se += (double)ym[j] - expm1((double)in[j]);
                sx += (double)in[j];
                cnt++;
            }
        }
        xs[nbins] = sx / cnt;
        ys[nbins] = expm1(xs[nbins]) + se / cnt;
        nbins++;
    }
    for (int deg = 4; deg <= 8; deg++) {
        // Fit u + sum_{k=2}^{deg} c_k * u^k  (dim = deg - 1)
        int dim = deg - 1;
        double A[12][12] = {{0}}, bv[12] = {0}, c[12] = {0};
        for (int i = 0; i < nbins; i++) {
            double u = xs[i], y = ys[i] - u;
            double basis[12];
            double pk = u * u;
            for (int k = 0; k < dim; k++) { basis[k] = pk; pk *= u; }
            for (int r = 0; r < dim; r++) {
                bv[r] += basis[r] * y;
                for (int col = 0; col < dim; col++) A[r][col] += basis[r] * basis[col];
            }
        }
        solve_linear(dim, A, bv, c);
        double rms = 0, mx = 0;
        for (int i = 0; i < nbins; i++) {
            double u = xs[i], p = 0;
            for (int k = dim - 1; k >= 0; k--) p = p * u + c[k];
            double pred = u + u * u * p;
            float rf = (float)expm1(u);
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double r = fabs(pred - ys[i]) / ulp;
            if (r > mx) mx = r;
            rms += r * r;
        }
        rms = sqrt(rms / nbins);
        printf("  deg=%d (c2..c%d): rms=%.5f ULP max=%.5f ULP | ", deg, deg, rms, mx);
        for (int k = 0; k < dim; k++) printf("c%d=%.8g ", k + 2, c[k]);
        printf("\n");
    }

    // Also test deg=6 with c2=0.5 fixed, and test all standard Horner/Estrin schemes!
    free(in); free(ym); free(ye);
    return 0;
}
