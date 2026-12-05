#pragma STDC FP_CONTRACT OFF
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
    float (*volatile p_powf)(float, float) = powf;
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;

    double EXP2_T[128], INVC[128], LOG2_T[128];
    for (int j = 0; j < 128; j++) {
        EXP2_T[j] = p_exp2((double)j / 128.0);
        double c = 1.0 + (double)j / 128.0;
        INVC[j] = 1.0 / c;
        LOG2_T[j] = p_log2(c);
    }

    /* 1. Solve exp2 polynomial on ALL y in [0.5, 1.0) (covers j=64..127 and j=0) + [0, 0.5) */
    int cap = 200000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (uint32_t u = 0x3e000000u; u < 0x3f800000u && n + 2 <= cap; u += 13) {
        float y = u2f(u);
        double dy = (double)y;
        double kd = rint(dy * 128.0);
        int64_t k = (int64_t)kd;
        double r = dy - kd * (1.0 / 128.0);
        int j = (int)(k & 127);
        int e = (int)(k >> 7);
        double scale = ldexp(EXP2_T[j], e);
        float a = p_powf(2.0f, y);
        double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
        double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
        double cur = log(2.0) * r + 0.5 * log(2.0) * log(2.0) * r * r;
        if (cur < lo + 2e-9 || cur > hi - 2e-9) {
            ineqs[n++] = (Ineq){{ r, r*r, r*r*r, 1.0, 0 }, hi};
            ineqs[n++] = (Ineq){{ -r, -r*r, -r*r*r, -1.0, 0 }, -lo};
        }
    }
    printf("exp2 constraints: %d\n", n);

    double e2[5] = { log(2.0), 0.5*log(2.0)*log(2.0), 0, 0, 0 };
    double r2[5] = { 1e-4, 1e-2, 0, 0, 0 };
    int it2 = solve_ellipsoid(2, e2, r2, ineqs, n, 30000);
    printf("exp2 deg-2 (e1,e2) it=%d: e1=%a e2=%a\n", it2, e2[0], e2[1]);

    /* Test deg-2 + free e0 */
    {
        Ineq *in3 = malloc(n * sizeof(Ineq));
        for (int i = 0; i < n; i++) {
            in3[i].a[0] = ineqs[i].a[0];
            in3[i].a[1] = ineqs[i].a[1];
            in3[i].a[2] = ineqs[i].a[3]; /* d_e0 */
            in3[i].b = ineqs[i].b;
        }
        double e3[5] = { log(2.0), 0.5*log(2.0)*log(2.0), 0, 0, 0 };
        double r3[5] = { 1e-4, 1e-2, 1e-6, 0, 0 };
        int it3 = solve_ellipsoid(3, e3, r3, in3, n, 30000);
        printf("exp2 deg-2 (+e0)  it=%d: e0=%.17g e1=%a e2=%a\n", it3, 1.0+e3[2], e3[0], e3[1]);
        free(in3);
    }

    /* Test deg-3 (e1, e2, e3) */
    {
        double e3[5] = { log(2.0), 0.5*log(2.0)*log(2.0), log(2.0)*log(2.0)*log(2.0)/6.0, 0, 0 };
        double r3[5] = { 1e-4, 1e-2, 1.0, 0, 0 };
        int it3 = solve_ellipsoid(3, e3, r3, ineqs, n, 30000);
        printf("exp2 deg-3 (e1..3) it=%d: e1=%a e2=%a e3=%a\n", it3, e3[0], e3[1], e3[2]);
    }

    /* Verify deg-2 e2 on ALL [0.5, 1.0) (8.38M floats) */
    if (it2 >= 0) {
        int d = 0;
        for (uint32_t u = 0x3f000000u; u < 0x3f800000u; u++) {
            float y = u2f(u);
            double dy = (double)y, kd = rint(dy * 128.0);
            int64_t k = (int64_t)kd;
            double r = dy - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(r, fma(r, e2[1], e2[0]), 1.0);
            if (f2u((float)v) != f2u(p_powf(2.0f, y))) d++;
        }
        printf("Verify exp2 deg-2 on FULL [0.5, 1.0) (8,388,608): diffs = %d\n", d);
    }

    /* 2. Now solve log2 polynomial on powf(x, 128.0f) for x in [1, 1.5)!!
       Wait: powf(x, y) = my_exp2(y * my_log2(x))!
       Invert my_exp2: given apple = powf(x, 128.0f), bounds on t = 128*my_log2(x) are
       [inv_exp2(lo_a), inv_exp2(hi_a)] -> divide by 128 to get tight bounds on my_log2(x)!! */
    double E1 = e2[0], E2 = e2[1];
    n = 0;
    for (uint32_t u = 0x3f800000u; u < 0x3fc00000u && n + 2 <= cap; u += 1) {
        float x = u2f(u);
        uint32_t mant = u & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16);
        int e = 0;
        double m = (double)x;
        if (j == 128) { j = 0; e = 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double exact_l2 = p_log2((double)x);
        double t_ex = 128.0 * exact_l2;
        double kd = rint(t_ex * 128.0);
        int64_t k = (int64_t)kd;
        double re = t_ex - kd * (1.0 / 128.0);
        double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
        double m_pred = scale * fma(re, fma(re, E2, E1), 1.0);
        float a = p_powf(x, 128.0f);
        if (f2u((float)m_pred) != f2u(a) || ((u & 0x3f) == 0)) {
            double hi_a = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
            double lo_a = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
            /* Linearize around t_ex: d(my_exp2)/dt = scale * (E1 + 2*E2*re) */
            double deriv = scale * (E1 + 2.0 * E2 * re);
            double t_hi = t_ex + (hi_a - m_pred) / deriv;
            double t_lo = t_ex + (lo_a - m_pred) / deriv;
            double l_hi = t_hi / 128.0 - (double)e - LOG2_T[j];
            double l_lo = t_lo / 128.0 - (double)e - LOG2_T[j];
            double r2_l = r * r, r3_l = r2_l * r, r4_l = r2_l * r2_l;
            if (f2u((float)m_pred) != f2u(a) || fabs(t_hi - t_ex) < 5e-9 || fabs(t_lo - t_ex) < 5e-9) {
                ineqs[n++] = (Ineq){{ r, r2_l, r3_l, r4_l, 0 }, l_hi};
                ineqs[n++] = (Ineq){{ -r, -r2_l, -r3_l, -r4_l, 0 }, -l_lo};
            }
        }
    }
    printf("\nlog2 constraints: %d\n", n);
    double invln2 = 1.0 / log(2.0);
    double l3[5] = { invln2, -0.5*invln2, invln2/3.0, -0.25*invln2, 0 };
    double rl3[5] = { 1e-4, 1e-2, 1.0, 0, 0 };
    int itl3 = solve_ellipsoid(3, l3, rl3, ineqs, n, 40000);
    printf("log2 deg-3 (l1..l3) it=%d:\n  l1=%a\n  l2=%a\n  l3=%a\n", itl3, l3[0], l3[1], l3[2]);

    double l4[5] = { invln2, -0.5*invln2, invln2/3.0, -0.25*invln2, 0 };
    double rl4[5] = { 1e-4, 1e-2, 1.0, 10.0, 0 };
    int itl4 = solve_ellipsoid(4, l4, rl4, ineqs, n, 40000);
    printf("log2 deg-4 (l1..l4) it=%d:\n  l1=%a\n  l2=%a\n  l3=%a\n  l4=%a\n", itl4, l4[0], l4[1], l4[2], l4[3]);

    /* Test combined powf(x, y) with solved log2 + exp2! */
    double *lu = (itl3 >= 0) ? l3 : l4;
    int deg = (itl3 >= 0) ? 3 : 4;
    int d_128 = 0, d_10 = 0, d_rand = 0;
    for (uint32_t u = 0x3f800000u; u < 0x3fc00000u; u += 1) {
        float x = u2f(u);
        uint32_t mant = u & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16), e = 0;
        double m = (double)x;
        if (j == 128) { j = 0; e = 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = (deg == 3) ? r * fma(r, fma(r, lu[2], lu[1]), lu[0])
                                 : r * fma(r, fma(r, fma(r, lu[3], lu[2]), lu[1]), lu[0]);
        double l2x = (double)e + (LOG2_T[j] + poly);
        double t = 128.0 * l2x;
        double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
        double re = t - kd * (1.0 / 128.0);
        double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
        if (f2u((float)v) != f2u(p_powf(x, 128.0f))) d_128++;
    }
    /* Test powf(10.0f, y) across y in [-38, 38] */
    uint32_t u10 = f2u(10.0f);
    {
        uint32_t mant = u10 & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16), e = (int)(u10 >> 23) - 127;
        double m = (double)u2f(0x3f800000u | mant);
        if (j == 128) { j = 0; e += 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double poly = (deg == 3) ? r * fma(r, fma(r, lu[2], lu[1]), lu[0])
                                 : r * fma(r, fma(r, fma(r, lu[3], lu[2]), lu[1]), lu[0]);
        double l2_10 = (double)e + (LOG2_T[j] + poly);
        for (uint32_t u = 0x3b000000u; u < 0x42180000u; u += 13) {
            float y = u2f(u);
            double t = (double)y * l2_10;
            double kd = rint(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
            if (f2u((float)v) != f2u(p_powf(10.0f, y))) d_10++;
        }
    }
    printf("Verify combined: powf(x, 128) [4.19M] diffs=%d, powf(10, y) [9M] diffs=%d\n", d_128, d_10);
    return 0;
}
