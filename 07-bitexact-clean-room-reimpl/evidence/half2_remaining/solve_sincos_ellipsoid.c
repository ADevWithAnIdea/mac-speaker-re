#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

/* Ellipsoid feasibility solver for d <= 5 variables:
 * Find x in R^d such that for all i in [0, m): lo[i] <= a[i] . x + b[i] <= hi[i]
 * Work in normalized coordinates x = x0 + S * z, |z| <= 1 initially. */
static int solve_ellipsoid(int d, int m, const double *A, const double *B, const double *LO, const double *HI,
                           const double *x0, const double *scale, double *x_out) {
    double z[6] = {0};
    double P[6][6];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = 1.0;

    int best_viol = m;
    double best_z[6] = {0};

    for (int iter = 0; iter < 600; iter++) {
        /* Find most violated constraint (normalized by its interval width or residual) */
        double worst_gap = 0.0;
        int worst_i = -1;
        int worst_sgn = 0; /* +1: a.x > hi (need g = +a), -1: a.x < lo (need g = -a) */
        int nviol = 0;

        double x[6];
        for (int j = 0; j < d; j++) x[j] = x0[j] + scale[j] * z[j];

        for (int i = 0; i < m; i++) {
            const double *ai = A + i * d;
            double v = B[i];
            for (int j = 0; j < d; j++) v += ai[j] * x[j];
            if (v > HI[i]) {
                nviol++;
                double gap = (v - HI[i]) / (HI[i] - LO[i] + 1e-30);
                if (gap > worst_gap) { worst_gap = gap; worst_i = i; worst_sgn = +1; }
            } else if (v < LO[i]) {
                nviol++;
                double gap = (LO[i] - v) / (HI[i] - LO[i] + 1e-30);
                if (gap > worst_gap) { worst_gap = gap; worst_i = i; worst_sgn = -1; }
            }
        }
        if (nviol < best_viol) {
            best_viol = nviol;
            memcpy(best_z, z, sizeof(z));
        }
        if (nviol == 0) {
            /* Keep going a little with Chebyshev centering? No, first return 0-violation solution! */
            break;
        }
        /* Subgradient g in z-space: g[j] = worst_sgn * A[worst_i][j] * scale[j] */
        double g[6];
        const double *ai = A + worst_i * d;
        for (int j = 0; j < d; j++) g[j] = worst_sgn * ai[j] * scale[j];

        /* Pg = P * g, denom = sqrt(g^T P g) */
        double Pg[6] = {0};
        double gPg = 0.0;
        for (int j = 0; j < d; j++) {
            for (int k = 0; k < d; k++) Pg[j] += P[j][k] * g[k];
            gPg += g[j] * Pg[j];
        }
        if (gPg <= 0.0) break;
        double s = sqrt(gPg);
        /* Deep cut alpha = (g . z - rhs) / s */
        double v = B[worst_i];
        for (int j = 0; j < d; j++) v += ai[j] * x[j];
        double excess = (worst_sgn > 0) ? (v - HI[worst_i]) : (LO[worst_i] - v);
        double alpha = excess / s;
        if (alpha >= 1.0) {
            /* Infeasible in current ellipsoid! */
            printf("  [ellipsoid iter %d: alpha=%.3f >= 1, best_viol=%d]\n", iter, alpha, best_viol);
            break;
        }
        if (alpha < 0.0) alpha = 0.0;
        double tau = (1.0 + d * alpha) / (d + 1.0);
        double sigma = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        double delta = ((double)d * d / ((double)d * d - 1.0)) * (1.0 - alpha * alpha);

        for (int j = 0; j < d; j++) z[j] -= tau * Pg[j] / s;
        for (int j = 0; j < d; j++) {
            for (int k = 0; k < d; k++) {
                P[j][k] = delta * (P[j][k] - sigma * (Pg[j] * Pg[k]) / gPg);
            }
        }
    }
    for (int j = 0; j < d; j++) x_out[j] = x0[j] + scale[j] * best_z[j];
    return best_viol;
}

int main(void) {
    /* ===== 1. Solve S(r) = r + s3*r^3 + s5*r^5 + s7*r^7 (3 vars) ===== */
    {
        FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/sin_csts.bin", "rb");
        fseek(f, 0, SEEK_END);
        int m = (int)(ftell(f) / (3 * sizeof(double)));
        fseek(f, 0, SEEK_SET);
        double *raw = malloc(m * 3 * sizeof(double));
        fread(raw, sizeof(double), m * 3, f);
        fclose(f);

        double *A = malloc(m * 3 * sizeof(double));
        double *B = malloc(m * sizeof(double));
        double *LO = malloc(m * sizeof(double));
        double *HI = malloc(m * sizeof(double));
        for (int i = 0; i < m; i++) {
            double r = raw[3*i], r2 = r*r, r3 = r*r2;
            A[3*i + 0] = r3;
            A[3*i + 1] = r3 * r2;
            A[3*i + 2] = r3 * r2 * r2;
            B[i] = r;
            LO[i] = raw[3*i + 1];
            HI[i] = raw[3*i + 2];
        }
        double x0[3] = {-0x1.5555452e0bcaep-3, 0x1.11073eff50e9fp-7, -0x1.99464a47f575fp-13};
        double sc[3] = {1e-5, 1e-4, 1e-4};
        double sol[3];
        int viol = solve_ellipsoid(3, m, A, B, LO, HI, x0, sc, sol);
        printf("=== S(r) deg-7 (3 vars) ellipsoid: viol = %d / %d ===\n", viol, m);
        printf("  s3 = %+.16e  (%a, 0x%016llx)\n", sol[0], sol[0], (unsigned long long)d2u(sol[0]));
        printf("  s5 = %+.16e  (%a, 0x%016llx)\n", sol[1], sol[1], (unsigned long long)d2u(sol[1]));
        printf("  s7 = %+.16e  (%a, 0x%016llx)\n", sol[2], sol[2], (unsigned long long)d2u(sol[2]));

        /* Verify on ALL [0, pi/4]! */
        uint32_t u_pio4 = f2u((float)(M_PI / 4.0));
        int d_all = 0;
        for (uint32_t u = 0; u <= u_pio4; u++) {
            float x = u2f(u);
            double r = (double)x, r2 = r * r;
            float p = (float)fma(r * r2, fma(r2, fma(r2, sol[2], sol[1]), sol[0]), r);
            if (f2u(p) != f2u(sinf(x))) {
                if (d_all < 5) printf("  S FULL diff 0x%08x: sinf=0x%08x pred=0x%08x\n", u, f2u(sinf(x)), f2u(p));
                d_all++;
            }
        }
        printf("  S(r) VERIFY ALL %u floats in [0, pi/4]: DIFFS = %d\n", u_pio4 + 1, d_all);
        free(raw); free(A); free(B); free(LO); free(HI);
    }

    /* ===== 2. Solve C(r) = 1 + c2*r^2 + c4*r^4 + c6*r^6 + c8*r^8 (4 vars) ===== */
    {
        FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/cos_csts.bin", "rb");
        fseek(f, 0, SEEK_END);
        int m = (int)(ftell(f) / (3 * sizeof(double)));
        fseek(f, 0, SEEK_SET);
        double *raw = malloc(m * 3 * sizeof(double));
        fread(raw, sizeof(double), m * 3, f);
        fclose(f);

        double *A = malloc(m * 4 * sizeof(double));
        double *B = malloc(m * sizeof(double));
        double *LO = malloc(m * sizeof(double));
        double *HI = malloc(m * sizeof(double));
        for (int i = 0; i < m; i++) {
            double r = raw[3*i], r2 = r*r, r4 = r2*r2;
            A[4*i + 0] = r2;
            A[4*i + 1] = r4;
            A[4*i + 2] = r4 * r2;
            A[4*i + 3] = r4 * r4;
            B[i] = 1.0;
            LO[i] = raw[3*i + 1];
            HI[i] = raw[3*i + 2];
        }
        double x0[4] = {-0x1.ffffffc40f556p-2, 0x1.5555397ee021cp-5, -0x1.6c06a9cbb0363p-10, 0x1.98c6b89c17484p-16};
        double sc[4] = {1e-5, 1e-4, 1e-4, 1e-4};
        double sol[4];
        int viol = solve_ellipsoid(4, m, A, B, LO, HI, x0, sc, sol);
        printf("\n=== C(r) deg-8 (4 vars) ellipsoid: viol = %d / %d ===\n", viol, m);
        printf("  c2 = %+.16e  (%a, 0x%016llx)\n", sol[0], sol[0], (unsigned long long)d2u(sol[0]));
        printf("  c4 = %+.16e  (%a, 0x%016llx)\n", sol[1], sol[1], (unsigned long long)d2u(sol[1]));
        printf("  c6 = %+.16e  (%a, 0x%016llx)\n", sol[2], sol[2], (unsigned long long)d2u(sol[2]));
        printf("  c8 = %+.16e  (%a, 0x%016llx)\n", sol[3], sol[3], (unsigned long long)d2u(sol[3]));

        uint32_t u_pio4 = f2u((float)(M_PI / 4.0));
        int d_all = 0;
        for (uint32_t u = 0; u <= u_pio4; u++) {
            float x = u2f(u);
            double r = (double)x, r2 = r * r;
            float p = (float)fma(r2, fma(r2, fma(r2, fma(r2, sol[3], sol[2]), sol[1]), sol[0]), 1.0);
            if (f2u(p) != f2u(cosf(x))) {
                if (d_all < 5) printf("  C FULL diff 0x%08x: cosf=0x%08x pred=0x%08x\n", u, f2u(cosf(x)), f2u(p));
                d_all++;
            }
        }
        printf("  C(r) VERIFY ALL %u floats in [0, pi/4]: DIFFS = %d\n", u_pio4 + 1, d_all);
        free(raw); free(A); free(B); free(LO); free(HI);
    }

    return 0;
}
