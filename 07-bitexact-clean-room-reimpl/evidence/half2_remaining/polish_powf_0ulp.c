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

static uint64_t rng_s = 0x123456789abcdef1ULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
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

    /* 1. Accumulating LP for (E1, E2) on ALL 218M floats of powf(2, y) in [-1, 1) */
    double E1 = 0x1.62e4453e18dacp-1, E2 = 0x1.ebfbdff82c58ep-3;
    int cap = 300000;
    Ineq *ineqs = malloc(cap * sizeof(Ineq));
    int n = 0;
    for (int rnd = 0; rnd < 3; rnd++) {
        int diffs = 0;
        for (uint32_t u = 0x38000000u; u < 0x3f800000u; u++) {
            for (int sgn = 0; sgn < 2; sgn++) {
                float y = sgn ? -u2f(u) : u2f(u);
                double dy = (double)y, kd = round(dy * 128.0);
                int64_t k = (int64_t)kd;
                double r = dy - kd * (1.0 / 128.0);
                double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
                double v = scale * fma(r, fma(r, E2, E1), 1.0);
                float a = p_powf(2.0f, y);
                int isd = (f2u((float)v) != f2u(a));
                if (isd) diffs++;
                if ((isd || (rnd == 0 && (u & 0x7ff) == 0)) && n + 2 <= cap && fabs(r) > 1e-4) {
                    double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1)) / scale - 1.0;
                    double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1)) / scale - 1.0;
                    double cur = fma(r, fma(r, E2, E1), 0.0);
                    if (isd || cur < lo + 5e-11 || cur > hi - 5e-11) {
                        ineqs[n++] = (Ineq){{ r, r*r, 0, 0, 0 }, hi};
                        ineqs[n++] = (Ineq){{ -r, -r*r, 0, 0, 0 }, -lo};
                    }
                }
            }
        }
        printf("E round %d: diffs=%d / 218,103,808 (n=%d)\n", rnd, diffs, n);
        if (diffs == 0) break;
        double ev[5] = { E1, E2, 0, 0, 0 }, rv[5] = { 1e-9, 1e-7, 0, 0, 0 };
        int it = solve_ellipsoid(2, ev, rv, ineqs, n, 40000);
        printf("  LP it=%d: E1=%a E2=%a\n", it, ev[0], ev[1]);
        if (it >= 0) { E1 = ev[0]; E2 = ev[1]; } else break;
    }

    /* 2. Accumulating LP for (L1, L2, L3, L4) on ALL 8.38M floats of x in [1, 2) with y=128 & y=100 */
    double L1 = 0x1.71547652b8186p+0, L2 = -0x1.7154763d2c634p-1;
    double L3 = 0x1.ec70f15bc93cfp-2, L4 = -0x1.71aa69a6e0648p-2;
    n = 0;
    for (int rnd = 0; rnd < 3; rnd++) {
        int diffs = 0;
        for (uint32_t u = 0x3f800000u; u < 0x40000000u; u++) {
            float x = u2f(u);
            uint32_t mant = u & 0x7fffffu;
            int j = (int)((mant + 0x8000u) >> 16), e = 0;
            double m = (double)x;
            if (j == 128) { j = 0; e = 1; m *= 0.5; }
            double r = fma(m, INVC[j], -1.0);
            double poly = r * fma(r, fma(r, fma(r, L4, L3), L2), L1);
            double l2x = (double)e + (LOG2_T[j] + poly);
            double y = (u < 0x3fc00000u) ? 128.0 : 100.0;
            double t = y * l2x;
            double kd = round(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double scale = ldexp(EXP2_T[k & 127], (int)(k >> 7));
            double v = scale * fma(re, fma(re, E2, E1), 1.0);
            float a = p_powf(x, (float)y);
            int isd = (f2u((float)v) != f2u(a));
            if (isd) diffs++;
            if ((isd || (rnd == 0 && (u & 0x7f) == 0)) && n + 2 <= cap) {
                double hi_a = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
                double lo_a = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
                double deriv = scale * (E1 + 2.0 * E2 * re);
                double p_hi = (t + (hi_a - v) / deriv) / y - (double)e - LOG2_T[j];
                double p_lo = (t + (lo_a - v) / deriv) / y - (double)e - LOG2_T[j];
                if (isd || poly < p_lo + 1e-11 || poly > p_hi - 1e-11) {
                    double r2 = r*r, r3 = r2*r, r4 = r2*r2;
                    ineqs[n++] = (Ineq){{ r, r2, r3, r4, 0 }, p_hi};
                    ineqs[n++] = (Ineq){{ -r, -r2, -r3, -r4, 0 }, -p_lo};
                }
            }
        }
        printf("L round %d: diffs=%d / 8,388,608 (n=%d)\n", rnd, diffs, n);
        if (diffs == 0) break;
        double lv[5] = { L1, L2, L3, L4, 0 }, rlv[5] = { 1e-9, 1e-7, 1e-5, 1e-3, 0 };
        int it = solve_ellipsoid(4, lv, rlv, ineqs, n, 60000);
        printf("  LP it=%d: L1=%a L2=%a L3=%a L4=%a\n", it, lv[0], lv[1], lv[2], lv[3]);
        if (it >= 0) { L1 = lv[0]; L2 = lv[1]; L3 = lv[2]; L4 = lv[3]; } else break;
    }

    /* 3. Stress test: 5M random (x, y) AND full powf(10.0f, y) in [-45, 38.5]! */
    int d_rand = 0, d_10 = 0;
    for (int i = 0; i < 5000000; i++) {
        uint32_t ux = ((1u + (xorshift32() % 253u)) << 23) | (xorshift32() & 0x7fffffu);
        float x = u2f(ux);
        double lx_a = p_log2((double)x);
        double ymax = 125.0 / (fabs(lx_a) + 0.05);
        if (ymax > 1000.0) ymax = 1000.0;
        float y = (float)((((double)xorshift32() / 4294967296.0) * 2.0 - 1.0) * ymax);
        if (y == 0.0f || y == 1.0f) continue;

        uint32_t mant = ux & 0x7fffffu;
        int j = (int)((mant + 0x8000u) >> 16), e = (int)(ux >> 23) - 127;
        double m = (double)u2f(0x3f800000u | mant);
        if (j == 128) { j = 0; e += 1; m *= 0.5; }
        double r = fma(m, INVC[j], -1.0);
        double l2x = (double)e + (LOG2_T[j] + r * fma(r, fma(r, fma(r, L4, L3), L2), L1));
        double t = (double)y * l2x;
        double kd = round(t * 128.0); int64_t k = (int64_t)kd;
        double re = t - kd * (1.0 / 128.0);
        double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
        if (f2u((float)v) != f2u(p_powf(x, y))) d_rand++;
    }
    uint32_t u10 = f2u(10.0f), m10 = u10 & 0x7fffffu;
    int j10 = (int)((m10 + 0x8000u) >> 16), e10 = (int)(u10 >> 23) - 127;
    double r10 = fma((double)u2f(0x3f800000u | m10), INVC[j10], -1.0);
    double l2_10 = (double)e10 + (LOG2_T[j10] + r10 * fma(r10, fma(r10, fma(r10, L4, L3), L2), L1));
    for (uint32_t u = 0x35000000u; u < 0x421a0000u; u += 1) {
        for (int sgn = 0; sgn < 2; sgn++) {
            float y = sgn ? -u2f(u) : u2f(u);
            if (y == 1.0f || y < -45.0f || y > 38.5f) continue;
            double t = (double)y * l2_10;
            double kd = round(t * 128.0); int64_t k = (int64_t)kd;
            double re = t - kd * (1.0 / 128.0);
            double v = ldexp(EXP2_T[k & 127], (int)(k >> 7)) * fma(re, fma(re, E2, E1), 1.0);
            if (f2u((float)v) != f2u(p_powf(10.0f, y))) d_10++;
        }
    }
    printf("FINAL STRESS: 5M random (x, y) diffs = %d / 5,000,000\n", d_rand);
    printf("FINAL EXHAUSTIVE powf(10.0f, y) [-45, 38.5] (~438M floats) diffs = %d\n", d_10);
    return 0;
}
