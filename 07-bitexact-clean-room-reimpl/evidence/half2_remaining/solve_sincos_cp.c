#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static inline void y_interval(float y, double *lo, double *hi) {
    uint32_t uy = f2u(y);
    float prev, next;
    if (y > 0.0f) { prev = u2f(uy - 1); next = u2f(uy + 1); }
    else if (y < 0.0f) { prev = u2f(uy + 1); next = u2f(uy - 1); }
    else { *lo = -ldexp(1.0, -150); *hi = ldexp(1.0, -150); return; }
    *lo = 0.5 * ((double)y + (double)prev);
    *hi = 0.5 * ((double)y + (double)next);
}

static int solve_ellipsoid(int d, int m, const double *A, const double *B, const double *LO, const double *HI,
                           const double *x0, const double *scale, double *x_out) {
    double z[6] = {0};
    double P[6][6];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = 1.0;

    int best_viol = m;
    double best_z[6] = {0};
    for (int iter = 0; iter < 800; iter++) {
        double worst_gap = 0.0;
        int worst_i = -1, worst_sgn = 0, nviol = 0;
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
        if (nviol < best_viol) { best_viol = nviol; memcpy(best_z, z, sizeof(z)); }
        if (nviol == 0) break;

        double g[6];
        const double *ai = A + worst_i * d;
        for (int j = 0; j < d; j++) g[j] = worst_sgn * ai[j] * scale[j];
        double Pg[6] = {0}, gPg = 0.0;
        for (int j = 0; j < d; j++) {
            for (int k = 0; k < d; k++) Pg[j] += P[j][k] * g[k];
            gPg += g[j] * Pg[j];
        }
        if (gPg <= 0.0) break;
        double s = sqrt(gPg);
        double v = B[worst_i];
        for (int j = 0; j < d; j++) v += ai[j] * x[j];
        double excess = (worst_sgn > 0) ? (v - HI[worst_i]) : (LO[worst_i] - v);
        double alpha = excess / s;
        if (alpha >= 1.0) break;
        if (alpha < 0.0) alpha = 0.0;
        double tau = (1.0 + d * alpha) / (d + 1.0);
        double sigma = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        double delta = ((double)d * d / ((double)d * d - 1.0)) * (1.0 - alpha * alpha);
        for (int j = 0; j < d; j++) z[j] -= tau * Pg[j] / s;
        for (int j = 0; j < d; j++)
            for (int k = 0; k < d; k++)
                P[j][k] = delta * (P[j][k] - sigma * (Pg[j] * Pg[k]) / gPg);
    }
    for (int j = 0; j < d; j++) x_out[j] = x0[j] + scale[j] * best_z[j];
    return best_viol;
}

int main(void) {
    uint32_t u_pio4 = f2u((float)(M_PI / 4.0));
    const int MAXM = 50000;
    double *A = malloc(MAXM * 4 * sizeof(double));
    double *B = malloc(MAXM * sizeof(double));
    double *LO = malloc(MAXM * sizeof(double));
    double *HI = malloc(MAXM * sizeof(double));

    /* ===== 1. Iterative cutting-plane for S(r) (deg-7: s3, s5, s7) ===== */
    {
        double sol[3] = {-0x1.5555452e0bcaep-3, 0x1.11073eff50e9fp-7, -0x1.99464a47f575fp-13};
        double x0[3]  = {-0x1.5555452e0bcaep-3, 0x1.11073eff50e9fp-7, -0x1.99464a47f575fp-13};
        double sc[3]  = {1e-5, 1e-4, 1e-4};
        int m = 0;
        int strides[6] = {64, 16, 4, 1, 1, 1};
        for (int rd = 0; rd < 6; rd++) {
            int st = strides[rd];
            int diffs = 0, added = 0;
            for (uint32_t u = 0x38000000u; u <= u_pio4; u += st) {
                float x = u2f(u);
                double r = (double)x, r2 = r * r;
                float p = (float)fma(r * r2, fma(r2, fma(r2, sol[2], sol[1]), sol[0]), r);
                float y = sinf(x);
                if (f2u(p) != f2u(y)) {
                    diffs++;
                    if (m < MAXM && added < 4000) {
                        double lo, hi;
                        y_interval(y, &lo, &hi);
                        A[3*m+0] = r*r2; A[3*m+1] = r*r2*r2; A[3*m+2] = r*r2*r2*r2;
                        B[m] = r; LO[m] = lo; HI[m] = hi;
                        m++; added++;
                    }
                }
            }
            printf("S round %d (stride %2d): diffs=%d, total_csts=%d\n", rd, st, diffs, m);
            if (st == 1 && diffs == 0) break;
            int viol = solve_ellipsoid(3, m, A, B, LO, HI, x0, sc, sol);
            printf("  ellipsoid viol=%d -> s3=%a s5=%a s7=%a\n", viol, sol[0], sol[1], sol[2]);
            if (viol > 0) break;
        }
        /* Also check [0, 0x38000000) */
        int d_tiny = 0;
        for (uint32_t u = 0; u < 0x38000000u; u += 1024) {
            float x = u2f(u);
            double r = (double)x, r2 = r * r;
            float p = (float)fma(r * r2, fma(r2, fma(r2, sol[2], sol[1]), sol[0]), r);
            if (f2u(p) != f2u(sinf(x))) d_tiny++;
        }
        printf("S FINAL: s3=%a (0x%016llx) s5=%a (0x%016llx) s7=%a (0x%016llx) tiny_diffs=%d\n\n",
               sol[0], (unsigned long long)d2u(sol[0]),
               sol[1], (unsigned long long)d2u(sol[1]),
               sol[2], (unsigned long long)d2u(sol[2]), d_tiny);
    }

    /* ===== 2. Iterative cutting-plane for C(r) (deg-8: c2, c4, c6, c8) ===== */
    {
        double sol[4] = {-0x1.ffffffcb84d95p-2, 0x1.55553c79372b9p-5, -0x1.6c07f1a8ee057p-10, 0x1.9916af2c11027p-16};
        double x0[4]  = {-0x1.ffffffcb84d95p-2, 0x1.55553c79372b9p-5, -0x1.6c07f1a8ee057p-10, 0x1.9916af2c11027p-16};
        double sc[4]  = {1e-7, 1e-6, 1e-6, 1e-6};
        int m = 0;
        /* Load initial cos_csts.bin first! */
        FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/cos_csts.bin", "rb");
        fseek(f, 0, SEEK_END);
        int m0 = (int)(ftell(f) / (3 * sizeof(double)));
        fseek(f, 0, SEEK_SET);
        double *raw = malloc(m0 * 3 * sizeof(double));
        fread(raw, sizeof(double), m0 * 3, f);
        fclose(f);
        for (int i = 0; i < m0 && m < MAXM - 5000; i++) {
            double r = raw[3*i], r2 = r*r, r4 = r2*r2;
            A[4*m+0] = r2; A[4*m+1] = r4; A[4*m+2] = r4*r2; A[4*m+3] = r4*r4;
            B[m] = 1.0; LO[m] = raw[3*i+1]; HI[m] = raw[3*i+2];
            m++;
        }
        free(raw);

        for (int rd = 0; rd < 5; rd++) {
            int diffs = 0, added = 0;
            for (uint32_t u = 0x38000000u; u <= u_pio4; u++) {
                float x = u2f(u);
                double r = (double)x, r2 = r * r;
                float p = (float)fma(r2, fma(r2, fma(r2, fma(r2, sol[3], sol[2]), sol[1]), sol[0]), 1.0);
                float y = cosf(x);
                if (f2u(p) != f2u(y)) {
                    diffs++;
                    if (m < MAXM && added < 2000) {
                        double lo, hi;
                        y_interval(y, &lo, &hi);
                        double r4 = r2 * r2;
                        A[4*m+0] = r2; A[4*m+1] = r4; A[4*m+2] = r4*r2; A[4*m+3] = r4*r4;
                        B[m] = 1.0; LO[m] = lo; HI[m] = hi;
                        m++; added++;
                    }
                }
            }
            printf("C round %d (ALL floats): diffs=%d, total_csts=%d\n", rd, diffs, m);
            if (diffs == 0) break;
            int viol = solve_ellipsoid(4, m, A, B, LO, HI, x0, sc, sol);
            printf("  ellipsoid viol=%d -> c2=%a c4=%a c6=%a c8=%a\n", viol, sol[0], sol[1], sol[2], sol[3]);
            if (viol > 0) break;
        }
        printf("C FINAL: c2=%a (0x%016llx) c4=%a (0x%016llx) c6=%a (0x%016llx) c8=%a (0x%016llx)\n",
               sol[0], (unsigned long long)d2u(sol[0]),
               sol[1], (unsigned long long)d2u(sol[1]),
               sol[2], (unsigned long long)d2u(sol[2]),
               sol[3], (unsigned long long)d2u(sol[3]));
    }

    free(A); free(B); free(LO); free(HI);
    return 0;
}
