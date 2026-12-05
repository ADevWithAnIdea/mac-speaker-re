#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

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
    float (*volatile p_log10f)(float) = log10f;
    double (*volatile p_log10)(double) = log10;

    /* 1. Check vDSP_vdbcon for IA=-1, IC=-1 and in-place */
    float A[64], C[64], R[64], B = 0.73f;
    for (int i = 0; i < 64; i++) A[i] = 0.01f * (float)(i + 1);
    /* IA=-1, IC=-1 */
    vDSP_vdbcon(A + 63, -1, &B, C + 63, -1, 64, 1);
    float invB = 1.0f / B;
    int d_vv = 0, d_libm = 0;
    float tmp[64], vv[64]; int n64 = 64;
    for (int i = 0; i < 64; i++) tmp[i] = A[63 - i] * invB;
    vvlog10f(vv, tmp, &n64);
    for (int i = 0; i < 64; i++) {
        if (f2u(C[63 - i]) != f2u(20.0f * vv[i])) d_vv++;
        if (f2u(C[63 - i]) != f2u(20.0f * p_log10f(tmp[i]))) d_libm++;
    }
    printf("vDSP_vdbcon(IA=-1, IC=-1): vs vvlog10f=%d, vs log10f=%d\n", d_vv, d_libm);
    /* In-place IA=1, IC=1 */
    memcpy(R, A, sizeof(A));
    vDSP_vdbcon(R, 1, &B, R, 1, 64, 1);
    int d_ip = 0;
    for (int i = 0; i < 64; i++) tmp[i] = A[i] * invB;
    vvlog10f(vv, tmp, &n64);
    for (int i = 0; i < 64; i++) if (f2u(R[i]) != f2u(20.0f * vv[i])) d_ip++;
    printf("vDSP_vdbcon in-place (IA=1, IC=1): diffs=%d\n", d_ip);

    /* 2. Check log10f table size N = 64 vs 128 on [1, 2) */
    double INVC[128], LOG10T[128];
    for (int N = 64; N <= 128; N *= 2) {
        for (int j = 0; j < N; j++) {
            double c = 1.0 + (double)j / (double)N;
            INVC[j] = 1.0 / c;
            LOG10T[j] = p_log10(c);
        }
        int cap = 100000;
        Ineq *ineqs = malloc(cap * sizeof(Ineq));
        int ni = 0;
        for (uint32_t u = 0x3f800001u; u < 0x40000000u && ni + 2 <= cap; u += 1) {
            float x = u2f(u);
            uint32_t mant = u & 0x7fffffu;
            int sh = (N == 64) ? 17 : 16;
            int j = (int)((mant + (1u << (sh - 1))) >> sh);
            int e = 0;
            double m = (double)x;
            if (j == N) { j = 0; e = 1; m *= 0.5; }
            double r = fma(m, INVC[j], -1.0);
            float a = p_log10f(x);
            double ex = p_log10((double)x);
            if (f2u(a) != f2u((float)ex) || ((u & 0x1ff) == 0)) {
                double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) - (double)e * p_log10(2.0) - LOG10T[j];
                double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) - (double)e * p_log10(2.0) - LOG10T[j];
                double r2 = r*r, r3 = r2*r, r4 = r2*r2;
                ineqs[ni++] = (Ineq){{ r, r2, r3, r4, 0 }, hi};
                ineqs[ni++] = (Ineq){{ -r, -r2, -r3, -r4, 0 }, -lo};
            }
        }
        double invln10 = 1.0 / log(10.0);
        double c3[5] = { invln10, -0.5*invln10, invln10/3.0, -0.25*invln10, 0 };
        double r3[5] = { 1e-4, 1e-2, 1.0, 10.0, 0 };
        int it3 = solve_ellipsoid(3, c3, r3, ineqs, ni, 30000);
        int d3 = 0;
        if (it3 >= 0) {
            for (uint32_t u = 0x3f800001u; u < 0x40000000u; u++) {
                uint32_t mant = u & 0x7fffffu;
                int sh = (N == 64) ? 17 : 16;
                int j = (int)((mant + (1u << (sh - 1))) >> sh), e = 0;
                double m = (double)u2f(u);
                if (j == N) { j = 0; e = 1; m *= 0.5; }
                double r = fma(m, INVC[j], -1.0);
                double v = fma((double)e, p_log10(2.0), LOG10T[j] + r * fma(r, fma(r, c3[2], c3[1]), c3[0]));
                if (f2u((float)v) != f2u(p_log10f(u2f(u)))) d3++;
            }
        }
        printf("log10f N=%3d deg-3 (ni=%d): it=%d diffs_on_[1,2)=%d  c1=%a c2=%a c3=%a\n",
               N, ni, it3, d3, c3[0], c3[1], c3[2]);
        free(ineqs);
    }
    return 0;
}
