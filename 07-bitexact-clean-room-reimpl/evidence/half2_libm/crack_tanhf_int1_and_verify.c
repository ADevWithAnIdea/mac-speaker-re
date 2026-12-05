#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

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

static inline float eval_horner(float x, const float c[5]) {
    float x2 = x * x;
    float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c[4], c[3]), c[2]), c[1]), c[0]);
    return fmaf(x, x2 * p, x);
}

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

static double EXP2_TAB[128];

static inline double cr_expf_kernel_d(double xd) {
    const double INV_LN2_128 = 184.66496523378731644887011641986;
    const double LN2_128_HI  = 0.00541521234812457272982212594889;
    const double LN2_128_LO  = 1.81247656561614483584967474e-19;
    const double C1          = 1.0000009160801864;

    double kd = rint(xd * INV_LN2_128);
    int64_t k = (int64_t)kd;
    double r = fma(-kd, LN2_128_LO, fma(-kd, LN2_128_HI, xd));

    int j = (int)(k & 127);
    int64_t m = k >> 7;
    uint64_t tu = d2u(EXP2_TAB[j]) + ((uint64_t)m << 52);
    double s = u2d(tu);
    double poly = fma(r, fma(r, 0.5, C1), 1.0);
    return s * poly;
}

static float INT1_C[5];

static inline float cr_tanhf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t sgn = ux & 0x80000000u;

    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x; // NaN preserving payload
        return u2f(sgn | 0x3f800000u);      // +-1.0f for +-Inf
    }
    if (ax < 0x3e000000u) { // |x| < 0.125f
        float x2 = x * x;
        return fmaf(x, x2 * fmaf(u2f(0x3e075604u), x2, u2f(0xbeaaa9edu)), x);
    }
    if (ax < 0x3f000000u) { // 0.125f <= |x| < 0.5f
        return eval_horner(x, INT1_C);
    }
    if (ax < 0x3f400000u) { // 0.5f <= |x| < 0.75f
        const float c2[5] = {
            u2f(0xbeaaa8aeu), u2f(0x3e0851d2u), u2f(0xbd585d60u),
            u2f(0x3c991673u), u2f(0xbb883eccu)
        };
        return eval_horner(x, c2);
    }
    if (ax >= 0x41102cb4u) { // |x| >= 9.01091385f -> +-1.0f
        return u2f(sgn | 0x3f800000u);
    }
    float fx = u2f(ax);
    double e = cr_expf_kernel_d(-2.0 * (double)fx);
    float r = (float)((1.0 - e) / (1.0 + e));
    return u2f(f2u(r) | sgn);
}

typedef struct {
    uint64_t start;
    uint64_t end;
    uint64_t diffs;
    uint32_t first_u[5];
    uint32_t first_got[5];
    uint32_t first_ref[5];
    int n_first;
} Task;

static void *verify_worker(void *arg) {
    Task *t = (Task *)arg;
    uint64_t diffs = 0;
    int nf = 0;
    for (uint64_t u = t->start; u < t->end; u++) {
        float x = u2f((uint32_t)u);
        float got = cr_tanhf(x);
        float ref = tanhf(x);
        uint32_t ug = f2u(got), ur = f2u(ref);
        if (ug != ur) {
            diffs++;
            if (nf < 5) {
                t->first_u[nf] = (uint32_t)u;
                t->first_got[nf] = ug;
                t->first_ref[nf] = ur;
                nf++;
            }
        }
    }
    t->diffs = diffs;
    t->n_first = nf;
    return NULL;
}

int main(void) {
    for (int j = 0; j < 128; j++) EXP2_TAB[j] = exp2((double)j / 128.0);

    // Crack Interval 1 [0.125, 0.50) with denser 200k points!
    const double xa = 0.125, xb = 0.50;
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

    uint32_t u0 = f2u((float)xa), u1 = f2u((float)xb);
    uint32_t stride = (u1 - u0) / 250000;
    uint32_t *pts_u = malloc(300000 * sizeof(uint32_t));
    uint32_t *pts_y = malloc(300000 * sizeof(uint32_t));
    size_t npts = 0;
    for (uint32_t u = u0; u < u1; u += stride) {
        pts_u[npts] = u;
        pts_y[npts] = f2u(tanhf(u2f(u)));
        npts++;
    }

    double c_init[5] = {0};
    fit_remaining(NB, xs, ys, 0, c_init);
    uint64_t best_m = npts + 1;
    uint32_t u0_base = f2u((float)c_init[0]);

    for (int d0 = -2; d0 <= 2; d0++) {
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
            for (int d2 = -4; d2 <= 4; d2++) {
                double c3[5];
                c3[0] = c2[0]; c3[1] = c2[1];
                c3[2] = (double)u2f(u2_base + d2);
                fit_remaining(NB, xs, ys, 3, c3);
                uint32_t u3_base = f2u((float)c3[3]);
                for (int d3 = -4; d3 <= 4; d3++) {
                    double c4[5];
                    c4[0] = c3[0]; c4[1] = c3[1]; c4[2] = c3[2];
                    c4[3] = (double)u2f(u3_base + d3);
                    fit_remaining(NB, xs, ys, 4, c4);
                    uint32_t u4_base = f2u((float)c4[4]);
                    for (int d4 = -4; d4 <= 4; d4++) {
                        float cf[5] = {
                            (float)c4[0], (float)c4[1], (float)c4[2], (float)c4[3],
                            u2f(u4_base + d4)
                        };
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            if (f2u(eval_horner(u2f(pts_u[i]), cf)) != pts_y[i]) {
                                m++;
                                if (m >= best_m) break;
                            }
                        }
                        if (m < best_m) {
                            best_m = m;
                            for (int k = 0; k < 5; k++) INT1_C[k] = cf[k];
                            if (best_m == 0) {
                                // Immediately check exhaustive!
                                uint64_t ex = 0;
                                for (uint32_t u = u0; u < u1; u++) {
                                    if (f2u(eval_horner(u2f(u), cf)) != f2u(tanhf(u2f(u)))) { ex++; if (ex > 0) break; }
                                }
                                if (ex == 0) {
                                    printf("FOUND EXACT 0-DIFF INTERVAL 1 COEFFS!\n");
                                    goto found;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
found:
    printf("Interval 1 best_m (on %zu) = %llu:\n", npts, best_m);
    for (int k = 0; k < 5; k++) printf("  INT1_C[%d] = %.9g (0x%08x)\n", k, INT1_C[k], f2u(INT1_C[k]));
    free(pts_u); free(pts_y);

    // Exhaustive ALL 2^32 FLOAT32 VERIFICATION OF cr_tanhf!!
    const int NT = 8;
    pthread_t th[8];
    Task tasks[8];
    uint64_t span = (1ULL << 32) / NT;
    for (int i = 0; i < NT; i++) {
        tasks[i].start = i * span;
        tasks[i].end = (i == NT - 1) ? (1ULL << 32) : (i + 1) * span;
        pthread_create(&th[i], NULL, verify_worker, &tasks[i]);
    }
    uint64_t total_diffs = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        total_diffs += tasks[i].diffs;
        for (int j = 0; j < tasks[i].n_first; j++) {
            printf("  TANHF DIFF x=0x%08x (%.9g): got=0x%08x ref=0x%08x\n",
                   tasks[i].first_u[j], u2f(tasks[i].first_u[j]), tasks[i].first_got[j], tasks[i].first_ref[j]);
        }
    }
    printf("\nTANHF EXHAUSTIVE ALL 2^32 (4,294,967,296) FLOAT32 INPUTS: diffs = %llu\n", total_diffs);
    return 0;
}
